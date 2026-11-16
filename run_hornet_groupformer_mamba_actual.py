import math
import psutil
import os
"""
run_hornet_groupformer.py
=========================
Self-contained entry point for the HorNet-GroupFormer pipeline.

What this script does
---------------------
1. Loads the YAML config (config/cluster_tr/inv3_cluster_sttr_global_w3_b3.yaml)
   and fills in any missing fields that GroupFormer's ModelBuilder requires.
2. Patches the single-GPU / non-distributed edge-case in cluster_transformer.py
   so that dist.get_world_size() does not crash outside a DDP context.
3. Builds ModelBuilder with the HorNet-tiny backbone (already registered in
   group/models/backbone/__init__.py).
4. Constructs a VolleyballDataset + DataLoader that reads from the paths you
   specify in the PATHS section below.
5. Pulls one batch and runs a forward + backward pass, printing shapes and a
   loss value so you can confirm the whole pipeline is wired up correctly.

Usage
-----
    # Edit the PATHS block, then:
    python run_hornet_groupformer.py

Prerequisites
-------------
    pip install torch torchvision easydict pyyaml scikit-image Pillow
    # HorNet repo must be cloned and its path set in HORNET_REPO_PATH below
    # GroupFormer repo must be the parent directory of this script
"""

import sys
import os
import gc
import yaml
import pickle
import importlib
import types

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from easydict import EasyDict


# ─────────────────────────────────────────────────────────────────────────────
# 1. PATHS — edit these for your environment
# ─────────────────────────────────────────────────────────────────────────────

HORNET_REPO_PATH = "/home/s_divya2/GroupActivity/HorNet"       # cloned HorNet repo

# Volleyball dataset root (contains numbered sequence folders 0/, 1/, ...)
VOLLEY_DATA_PATH = "/home/s_divya2/GroupActivity/data/volleyball/videos"

# Pickle file produced by track extraction (nested-dict format)
TRACKS_PATH = "/home/s_divya2/GroupActivity/data/volleyball/tracks_normalized.pkl"

# Pose-keypoints JSON (one JSON object per line, COCO-style)
KEYPOINTS_PATH = "/home/s_divya2/GroupActivity/data/volleyball/volleyball_result_kpt.json"

# YAML config shipped with GroupFormer
CONFIG_PATH = os.environ.get(
    "MAMBA_CONFIG",
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "config", "cluster_tr", "inv3_cluster_sttr_global_w3_b3_mamba.yaml",
    ),
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ─────────────────────────────────────────────────────────────────────────────
# 2. Python-path setup
# ─────────────────────────────────────────────────────────────────────────────

GROUPFORMER_ROOT = os.path.dirname(os.path.abspath(__file__))
if GROUPFORMER_ROOT not in sys.path:
    sys.path.insert(0, GROUPFORMER_ROOT)

if HORNET_REPO_PATH not in sys.path:
    sys.path.insert(0, HORNET_REPO_PATH)


# ─────────────────────────────────────────────────────────────────────────────
# 3. BoxInfo stub — lets pickle.load succeed without the original package
# ─────────────────────────────────────────────────────────────────────────────

class BoxInfo:
    """
    Minimal stub that satisfies pickle when the original BoxInfo class from the
    track-extraction code is not available in this environment.
    All attributes are set dynamically from the pickled __dict__.
    """
    def __init__(self, *args, **kwargs):
        pass

# Register under every module name the pickler might look in
_fake_module = types.ModuleType("datasets.volleyball")
_fake_module.BoxInfo = BoxInfo
sys.modules.setdefault("datasets.volleyball", _fake_module)
sys.modules.setdefault("volleyball", _fake_module)


# ─────────────────────────────────────────────────────────────────────────────
# 4. Patch dist.get_world_size for single-GPU / non-DDP runs
# ─────────────────────────────────────────────────────────────────────────────

import torch.distributed as dist

_orig_get_world_size = dist.get_world_size

def _safe_get_world_size(group=None):
    try:
        return _orig_get_world_size(group)
    except Exception:
        return 1

dist.get_world_size = _safe_get_world_size


# ─────────────────────────────────────────────────────────────────────────────
# 5. Load and augment config
# ─────────────────────────────────────────────────────────────────────────────

def load_config(path: str) -> EasyDict:
    with open(path) as f:
        raw = yaml.safe_load(f)
    cfg = EasyDict(raw)

    # Flatten structure.* into the top level so ModelBuilder receives them
    # (the YAML nests everything under 'structure:')
    for k, v in cfg.structure.items():
        setattr(cfg, k, v)

    # Fields ModelBuilder.load_checkpoint() checks but the YAML omits
    cfg.checkpoint = None
    cfg.resume     = None
    cfg.evaluate   = False
    cfg.test_img   = False

    # HorNet-tiny outputs 256-ch RoI features; the YAML sets the main head
    # embed_features to 512.  Force it to 256 so the linear layers match.
    cfg.head.embed_features = 256
    cfg.embed_features      = 256   # belt-and-suspenders

    return cfg


# ─────────────────────────────────────────────────────────────────────────────
# 6. Build model
# ─────────────────────────────────────────────────────────────────────────────

def build_model(cfg: EasyDict) -> nn.Module:
    from group.models import ModelBuilder
    model = ModelBuilder(cfg)
    model = model.to(DEVICE)
    return model


# ─────────────────────────────────────────────────────────────────────────────
# 7. Dataset and DataLoader
# ─────────────────────────────────────────────────────────────────────────────

def make_transform(cfg: EasyDict) -> transforms.Compose:
    means = cfg.common.means
    stds  = cfg.common.stds
    return transforms.Compose([
        transforms.Resize((cfg.dataset.img_h, cfg.dataset.img_w)),
        transforms.ToTensor(),
        transforms.Normalize(mean=means, std=stds),
    ])


def build_dataloader(cfg: EasyDict, split: str = "train") -> DataLoader:
    """
    Constructs a VolleyballDataset for the requested split.

    Overrides data_path / tracks / keypoints in the YAML config with
    the paths defined at the top of this file, so you never have to
    edit the YAML manually.
    """
    from group.datasets.volleyball import VolleyballDataset

    ds_cfg = EasyDict(cfg.dataset[split])
    if split == "train":
        ds_cfg.seqs = list(cfg.dataset.train.seqs)
    ds_cfg.data_path = VOLLEY_DATA_PATH
    ds_cfg.tracks    = TRACKS_PATH
    ds_cfg.keypoints = KEYPOINTS_PATH

    transform = make_transform(cfg)
    dataset   = VolleyballDataset(ds_cfg, transform=transform)

    loader = DataLoader(
        dataset,
        batch_size=ds_cfg.batch_size,
        shuffle=(split == "train"),
        num_workers=6,           # reduced from 8 to ease GPU memory pressure
        pin_memory=(DEVICE == "cuda"),
        drop_last=(split == 'train'),
    )
    return loader


# ─────────────────────────────────────────────────────────────────────────────
# 8. Validation forward pass (no gradients)
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def validate_forward(model: nn.Module, loader: DataLoader, num_batches: int = 3):
    """Run `num_batches` batches through the model and report shapes."""
    model.eval()
    for batch_idx, batch in enumerate(loader):
        if batch_idx >= num_batches:
            break
        images, bboxes, actions, activities, poses, flows = batch
        images = images.to(DEVICE)
        bboxes = bboxes.to(DEVICE)
        poses  = poses.to(DEVICE)
        flows  = flows.to(DEVICE)

        actions_scores, activities_scores, aux_loss = model(images, bboxes, poses, flows)

        print(f"\n[Batch {batch_idx}]")
        print(f"  images         : {tuple(images.shape)}")
        print(f"  bboxes         : {tuple(bboxes.shape)}")
        print(f"  actions_scores : {[tuple(s.shape) for s in actions_scores]}")
        print(f"  activ_scores   : {[tuple(s.shape) for s in activities_scores]}")
        print(f"  aux_loss       : {aux_loss.item():.4f}")

        # Check for NaN / Inf in inputs
        for name, tensor in [("images", images), ("bboxes", bboxes), ("poses", poses)]:
            if not torch.isfinite(tensor).all():
                print(f"  WARNING: non-finite values in {name}!")


# ─────────────────────────────────────────────────────────────────────────────
# 9. Backward smoke test
# ─────────────────────────────────────────────────────────────────────────────

def smoke_test_backward(model: nn.Module, loader: DataLoader):
    """
    One-batch diagnostic using the exact training loss components.
    Checks which loss component produces non-finite gradients.
    """
    model.train()

    batch = next(iter(loader))
    images, bboxes, actions, activities, poses, flows = batch

    images = images.to(DEVICE)
    bboxes = bboxes.to(DEVICE)
    actions = actions.to(DEVICE)
    activities = activities.to(DEVICE).long()
    poses = poses.to(DEVICE)
    flows = flows.to(DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    scaler = torch.cuda.amp.GradScaler(enabled=(DEVICE == "cuda"))

    with torch.cuda.amp.autocast(enabled=False):

        actions_scores, activities_scores, aux_loss = model(
            images, bboxes, poses, flows
        )

        B = images.shape[0]
        T = actions.shape[1]
        N = actions.shape[2]

        action_targets = torch.mode(actions, dim=1).values
        action_targets = action_targets.reshape(B * N).long()

        action_loss = torch.tensor(0.0, device=DEVICE)

        for action_pred in actions_scores:
            action_pred = action_pred.reshape(
                B * N, action_pred.shape[-1]
            )
            action_loss = action_loss + torch.nn.functional.cross_entropy(
                action_pred, action_targets
            )

        action_loss = action_loss / len(actions_scores)

        activity_targets = activities.reshape(-1)

        activity_loss = torch.tensor(0.0, device=DEVICE)

        for activity_pred in activities_scores:
            activity_pred = activity_pred.reshape(
                -1, activity_pred.shape[-1]
            )
            activity_loss = activity_loss + torch.nn.functional.cross_entropy(
                activity_pred, activity_targets
            )

        activity_loss = activity_loss / len(activities_scores)

    print("\n" + "=" * 70)
    print("REAL-LOSS ONE-BATCH BACKWARD DIAGNOSTIC")
    print("=" * 70)
    print(f"Action loss   : {action_loss.item():.6f}")
    print(f"Activity loss : {activity_loss.item():.6f}")
    print(f"Aux loss      : {aux_loss.item():.6f}")
    print(f"Total loss    : {(action_loss + activity_loss + aux_loss).item():.6f}")

    losses = [
        ("action_loss", action_loss),
        ("activity_loss", activity_loss),
        ("aux_loss", aux_loss),
    ]

    for loss_name, test_loss in losses:

        optimizer.zero_grad(set_to_none=True)

        scaler.scale(test_loss).backward(
            retain_graph=(loss_name != "aux_loss")
        )

        bad_grads = [
            (name, (~torch.isfinite(param.grad)).sum().item())
            for name, param in model.named_parameters()
            if param.grad is not None
            and not torch.isfinite(param.grad).all()
        ]

        if bad_grads:
            print(f"\n[RESULT] {loss_name}: NON-FINITE GRADIENTS")
            for name, count in bad_grads[:10]:
                print(f"  {name}: {count}")
        else:
            print(f"\n[RESULT] {loss_name}: gradients are finite")

    print("\n" + "=" * 70)
    print("Diagnostic complete. No optimizer step performed.")
    print("=" * 70)


# ─────────────────────────────────────────────────────────────────────────────
# 10. Actual Training
# ─────────────────────────────────────────────────────────────────────────────


def build_test_loader(cfg):
    """
    Build the fixed TEST loader used only for reporting
    the performance of the best checkpoint.
    """

    from group.datasets.volleyball import VolleyballDataset

    ds_cfg = EasyDict(cfg.dataset.val)

    ds_cfg.data_path = (
        "/home/s_divya2/GroupActivity/data/volleyball/videos"
    )

    ds_cfg.tracks = (
        "/home/s_divya2/GroupActivity/data/volleyball/"
        "tracks_normalized.pkl"
    )

    ds_cfg.keypoints = (
        "/home/s_divya2/GroupActivity/data/volleyball/"
        "volleyball_result_kpt.json"
    )

    transform = make_transform(cfg)

    dataset = VolleyballDataset(
        ds_cfg,
        transform=transform
    )

    loader = DataLoader(
        dataset,
        batch_size=ds_cfg.batch_size,
        shuffle=False,
        num_workers=6,
        pin_memory=(str(DEVICE).startswith("cuda")),
        drop_last=False,
    )

    print(
        f"[TEST] Test samples: {len(dataset)}"
    )

    return loader


def evaluate_test(model, test_loader):
    """
    Evaluate the current best model on the fixed TEST set.

    The metric calculation matches the baseline evaluator:
      - action target = mode over the temporal dimension
      - action combined = sum of the two head softmax probabilities
      - activity combined = sum of the two head softmax probabilities

    This function is called ONLY when a new best checkpoint is saved.
    """

    model.eval()

    action_correct = [0, 0, 0]
    action_total = 0

    activity_correct = [0, 0, 0]
    activity_total = 0

    for batch_idx, batch in enumerate(test_loader):

        images, bboxes, actions, activities, poses, flows = batch

        images = images.to(DEVICE, non_blocking=True)
        bboxes = bboxes.to(DEVICE, non_blocking=True)
        actions = actions.to(DEVICE, non_blocking=True)
        activities = activities.to(DEVICE, non_blocking=True)
        poses = poses.to(DEVICE, non_blocking=True)
        flows = flows.to(DEVICE, non_blocking=True)

        action_outputs, activity_outputs, _ = model(
            images,
            bboxes,
            poses,
            flows
        )

        # -------------------------------------------------
        # INDIVIDUAL ACTION TARGET
        # -------------------------------------------------

        action_targets = torch.mode(
            actions,
            dim=1
        ).values

        # Flatten the mode result directly.
        # This avoids assuming a particular action tensor layout.
        action_targets = action_targets.reshape(-1).long()

        # -------------------------------------------------
        # ACTION HEADS
        # -------------------------------------------------

        action_probs = []

        for i, output in enumerate(action_outputs):

            output = output.reshape(
                action_targets.numel(),
                -1
            )

            preds = output.argmax(
                dim=1
            )

            action_correct[i] += (
                (preds == action_targets)
                .sum()
                .item()
            )

            action_probs.append(
                torch.softmax(output, dim=1)
            )

        # Combined action prediction
        combined_action_probs = (
            action_probs[0] +
            action_probs[1]
        )

        combined_action_preds = (
            combined_action_probs.argmax(dim=1)
        )

        action_correct[2] += (
            (combined_action_preds == action_targets)
            .sum()
            .item()
        )

        action_total += action_targets.numel()

        # -------------------------------------------------
        # GROUP ACTIVITY TARGET
        # -------------------------------------------------

        activity_targets = (
            activities
            .reshape(-1)
            .long()
        )

        # -------------------------------------------------
        # ACTIVITY HEADS
        # -------------------------------------------------

        activity_probs = []

        for i, output in enumerate(activity_outputs):

            output = output.reshape(
                -1,
                output.shape[-1]
            )

            preds = output.argmax(
                dim=1
            )

            activity_correct[i] += (
                (preds == activity_targets)
                .sum()
                .item()
            )

            activity_probs.append(
                torch.softmax(output, dim=1)
            )

        # Combined activity prediction
        combined_activity_probs = (
            activity_probs[0] +
            activity_probs[1]
        )

        combined_activity_preds = (
            combined_activity_probs.argmax(dim=1)
        )

        activity_correct[2] += (
            (combined_activity_preds == activity_targets)
            .sum()
            .item()
        )

        activity_total += activity_targets.numel()

        # Release TEST batch GPU tensors before loading
        # the next batch.
        del images
        del bboxes
        del actions
        del activities
        del poses
        del flows
        del action_outputs
        del activity_outputs
        del action_targets
        del activity_targets
        del action_probs
        del activity_probs
        del combined_action_probs
        del combined_activity_probs

        if str(DEVICE).startswith("cuda"):
            torch.cuda.empty_cache()

    # -------------------------------------------------
    # CALCULATE ACCURACIES
    # -------------------------------------------------

    action_names = [
        "action_head0",
        "action_head1",
        "action_combined"
    ]

    activity_names = [
        "activity_head0",
        "activity_head1",
        "activity_combined"
    ]

    action_acc = [
        100.0 * correct / action_total
        for correct in action_correct
    ]

    activity_acc = [
        100.0 * correct / activity_total
        for correct in activity_correct
    ]

    print("\n" + "=" * 60)
    print("BEST CHECKPOINT - TEST RESULTS")
    print("=" * 60)
    print(f"Test samples: {activity_total}")
    print()
    print("Individual Action Accuracy:")
    for name, acc in zip(action_names, action_acc):
        print(f"{name}: {acc:.4f}%")

    print()
    print("Group Activity Accuracy:")
    for name, acc in zip(activity_names, activity_acc):
        print(f"{name}: {acc:.4f}%")

    print("=" * 60)

    return {
        "action_head0": action_acc[0],
        "action_head1": action_acc[1],
        "action_combined": action_acc[2],
        "activity_head0": activity_acc[0],
        "activity_head1": activity_acc[1],
        "activity_combined": activity_acc[2],
    }




@torch.no_grad()
def evaluate_validation_loss(model, val_loader):
    model.eval()
    total = 0.0
    count = 0

    for batch in val_loader:
        images, bboxes, actions, activities, poses, flows = batch
        images = images.to(DEVICE)
        bboxes = bboxes.to(DEVICE)
        actions = actions.to(DEVICE).long()
        activities = activities.to(DEVICE).long()
        poses = poses.to(DEVICE)
        flows = flows.to(DEVICE)

        action_scores, activity_scores, aux_loss = model(
            images, bboxes, poses, flows
        )

        B, N = images.shape[0], actions.shape[2]
        action_targets = torch.mode(actions, dim=1).values.reshape(B * N)
        action_loss = sum(
            torch.nn.functional.cross_entropy(
                x.reshape(B * N, x.shape[-1]), action_targets
            ) for x in action_scores
        ) / len(action_scores)

        activity_targets = activities.reshape(-1)
        activity_loss = sum(
            torch.nn.functional.cross_entropy(
                x.reshape(-1, x.shape[-1]), activity_targets
            ) for x in activity_scores
        ) / len(activity_scores)

        loss = action_loss + activity_loss + aux_loss
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite validation loss")

        total += loss.item()
        count += 1

    if count == 0:
        raise RuntimeError("Validation loader is empty")

    model.train()
    return total / count


def train_model(model, train_loader, cfg):
    model.train()

    stage_mode = os.environ.get("MAMBA_STAGE", "stage1").lower()
    if stage_mode == "stage1":
        val_loader = build_dataloader(cfg, split="val")
        print(f"[Validation] Internal validation samples: {len(val_loader.dataset)}")
    elif stage_mode == "stage2":
        val_loader = None
        print("[Stage 2] Validation disabled; no test-based selection.")
    else:
        raise ValueError(f"Unknown MAMBA_STAGE: {stage_mode}")

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-4
    )

    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=[50, 100],
        gamma=0.1
    )

    scaler = torch.cuda.amp.GradScaler(
        enabled=False
    )

    num_epochs = int(os.environ.get("MAMBA_EPOCHS", "150"))
    print(f"[Training mode] {stage_mode}; epochs={num_epochs}")

    # -------------------------------------------------
    # CHECKPOINT RESUME
    # -------------------------------------------------

    ckpt_path = os.path.join(
        getattr(cfg, 'ckpt_dir', '.'),
        'latest_checkpoint.pth'
    )

    start_epoch = 0
    best_loss = float('inf')

    if os.path.isfile(ckpt_path):
        print(f"\n[Checkpoint] Loading: {ckpt_path}")

        checkpoint = torch.load(
            ckpt_path,
            map_location=DEVICE
        )

        model.load_state_dict(
            checkpoint['model_state_dict']
        )

        optimizer.load_state_dict(
            checkpoint['optimizer_state_dict']
        )

        scheduler.load_state_dict(
            checkpoint['scheduler_state_dict']
        )

        start_epoch = checkpoint['epoch'] + 1

        best_loss = checkpoint.get("best_val_loss", checkpoint.get("val_loss", float("inf")))

        print(
            f"[Checkpoint] Resuming from epoch "
            f"{start_epoch}/{num_epochs}"

        )
        print(
            f"[Checkpoint] Previous loss: "
            f"{checkpoint.get('loss', 'N/A')}"
        )

        del checkpoint

    else:
        print("\n[Checkpoint] No checkpoint found.")
        print("[Checkpoint] Starting training from epoch 1.")

    print("\n" + "=" * 60)
    print("Starting actual training")
    print(f"Epochs : {num_epochs}")
    print(f"Starting epoch : {start_epoch + 1}")
    print(f"LR     : {optimizer.param_groups[0]['lr']}")
    print("=" * 60)

    for epoch in range(start_epoch, num_epochs):

        model.train()

        running_loss = 0.0
        num_batches = 0

        # Per-head accuracy accumulators (reset every epoch)
        acc_counters = {
            'action_head0':   {'correct': 0, 'total': 0},
            'action_head1':   {'correct': 0, 'total': 0},
            'activity_head0': {'correct': 0, 'total': 0},
            'activity_head1': {'correct': 0, 'total': 0},
            'action_combined':   {'correct': 0, 'total': 0},
            'activity_combined': {'correct': 0, 'total': 0},
        }

        print(f"\n[Epoch {epoch + 1}/{num_epochs}]")

        for batch_idx, batch in enumerate(train_loader):

            images, bboxes, actions, activities, poses, flows = batch

            images = images.to(DEVICE, non_blocking=True)
            bboxes = bboxes.to(DEVICE, non_blocking=True)
            poses = poses.to(DEVICE, non_blocking=True)
            flows = flows.to(DEVICE, non_blocking=True)

            actions = actions.to(DEVICE).long()
            activities = activities.to(DEVICE).long()

            optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(
                enabled=False
            ):

                # -------------------------------------------------
                # Forward
                # -------------------------------------------------

                actions_scores, activities_scores, aux_loss = model(
                    images,
                    bboxes,
                    poses,
                    flows
                )

                # -------------------------------------------------
                # -------------------------------------------------
                # ACTION LOSS
                #
                # actions_scores is a list:
                # [actions_scores1, actions_scores2]
                #
                # Each prediction:
                # B*N, num_action_classes
                #
                # Dataset actions:
                # B,T,N
                # -------------------------------------------------

                B = images.shape[0]
                T = actions.shape[1]
                N = actions.shape[2]

                # Majority action over the temporal dimension
                action_targets = torch.mode(
                    actions,
                    dim=1
                ).values

                action_targets = action_targets.reshape(B * N).long()

                action_loss = torch.tensor(
                    0.0,
                    device=DEVICE
                )

                # Calculate loss for both action heads
                action_probs_sum = None
                for head_idx, action_pred in enumerate(actions_scores):

                    action_pred = action_pred.reshape(
                        B * N,
                        action_pred.shape[-1]
                    )

                    action_loss = action_loss + torch.nn.functional.cross_entropy(
                        action_pred,
                        action_targets
                    )

                    # --- Accuracy tracking (per head) ---
                    with torch.no_grad():
                        preds = torch.argmax(action_pred, dim=-1)
                        key = f'action_head{head_idx}'
                        acc_counters[key]['correct'] += (preds == action_targets).sum().item()
                        acc_counters[key]['total'] += action_targets.numel()

                        probs = torch.softmax(action_pred.float(), dim=-1)
                        action_probs_sum = probs if action_probs_sum is None else action_probs_sum + probs

                # --- Accuracy tracking (combined, averaged softmax over heads) ---
                with torch.no_grad():
                    combined_preds = torch.argmax(action_probs_sum, dim=-1)
                    acc_counters['action_combined']['correct'] += (combined_preds == action_targets).sum().item()
                    acc_counters['action_combined']['total'] += action_targets.numel()

                # Average action-head losses
                action_loss = action_loss / len(actions_scores)

                # -------------------------------------------------
                # ACTIVITY LOSS
                #
                # activities_scores is a list:
                # [activities_scores1, activities_scores2]
                #
                # Each prediction:
                # B, num_activity_classes
                #
                # Dataset:
                # B
                # -------------------------------------------------

                activity_targets = activities.to(
                    DEVICE
                ).long().reshape(-1)

                activity_loss = torch.tensor(
                    0.0,
                    device=DEVICE
                )

                # Calculate loss for both activity heads
                activity_probs_sum = None
                for head_idx, activity_pred in enumerate(activities_scores):

                    activity_pred = activity_pred.reshape(
                        -1,
                        activity_pred.shape[-1]
                    )

                    # --- NaN DEBUG: check logits BEFORE cross_entropy ---
                    if not torch.isfinite(activity_pred).all():
                        finite_mask = torch.isfinite(activity_pred)
                        n_bad = (~finite_mask).sum().item()
                        head_name = "group_tr/STTR head" if head_idx == 0 else "pose head"
                        print(f"[NaN DEBUG] batch {batch_idx}: activities_scores[{head_idx}] "
                              f"({head_name}) has {n_bad}/{activity_pred.numel()} "
                              f"non-finite logits BEFORE cross_entropy.")
                        if finite_mask.any():
                            print(f"    finite range: min={activity_pred[finite_mask].min().item():.4f} "
                                  f"max={activity_pred[finite_mask].max().item():.4f}")

                    # --- NaN DEBUG: check targets are in-range ---
                    n_classes = activity_pred.shape[-1]
                    bad_targets = (activity_targets < 0) | (activity_targets >= n_classes)
                    if bad_targets.any():
                        print(f"[NaN DEBUG] batch {batch_idx}: {bad_targets.sum().item()} "
                              f"out-of-range activity targets. "
                              f"target range=[{activity_targets.min().item()}, {activity_targets.max().item()}], "
                              f"num_classes={n_classes}")

                    # --- NaN DEBUG: per-head cross_entropy, checked individually ---
                    head_activity_loss = torch.nn.functional.cross_entropy(
                        activity_pred,
                        activity_targets
                    )

                    if not torch.isfinite(head_activity_loss):
                        head_name = "group_tr/STTR head" if head_idx == 0 else "pose head"
                        print(f"[NaN DEBUG] batch {batch_idx}: cross_entropy NaN for "
                              f"activities_scores[{head_idx}] ({head_name}), "
                              f"even though logits all finite="
                              f"{torch.isfinite(activity_pred).all().item()}")

                    # --- Accuracy tracking (per head) ---
                    if torch.isfinite(activity_pred).all():
                        with torch.no_grad():
                            preds = torch.argmax(activity_pred, dim=-1)
                            key = f'activity_head{head_idx}'
                            acc_counters[key]['correct'] += (preds == activity_targets).sum().item()
                            acc_counters[key]['total'] += activity_targets.numel()

                            probs = torch.softmax(activity_pred.float(), dim=-1)
                            if head_idx == 0:
                                activity_probs_sum = probs
                            else:
                                activity_probs_sum = probs if activity_probs_sum is None else activity_probs_sum + probs

                    activity_loss = activity_loss + head_activity_loss

                # Average activity-head losses
                activity_loss = activity_loss / len(activities_scores)

                # --- Accuracy tracking (combined, averaged softmax over heads) ---
                if activity_probs_sum is not None:
                    with torch.no_grad():
                        combined_preds = torch.argmax(activity_probs_sum, dim=-1)
                        acc_counters['activity_combined']['correct'] += (combined_preds == activity_targets).sum().item()
                        acc_counters['activity_combined']['total'] += activity_targets.numel()

                # -------------------------------------------------
                # TOTAL LOSS
                # -------------------------------------------------

                loss = (
                    action_loss
                    + activity_loss
                    + aux_loss
                )

        # -----------------------------------------------------
            # Backward + optimizer
            # -----------------------------------------------------

            # -----------------------------------------------------
            # NaN / Inf diagnostic
            # -----------------------------------------------------

            if not torch.isfinite(loss):
                print("\n" + "!" * 70)
                print("!!! NaN/Inf LOSS DETECTED !!!")
                print("!" * 70)

                print(f"Epoch        : {epoch + 1}")
                print(f"Batch        : {batch_idx + 1}")
                print(f"Action loss  : {action_loss.item()}")
                print(f"Activity loss: {activity_loss.item()}")
                print(f"Aux loss     : {aux_loss.item()}")

                print("\nInput finite checks:")
                print(
                    f"images : {torch.isfinite(images).all().item()}"
                )
                print(
                    f"bboxes : {torch.isfinite(bboxes).all().item()}"
                )
                print(
                    f"poses  : {torch.isfinite(poses).all().item()}"
                )
                print(
                    f"flows  : {torch.isfinite(flows).all().item()}"
                )

                raise RuntimeError(
                    "NaN/Inf loss detected. Training stopped."
                )

            loss.backward()
            bad_grads = [(name, (~torch.isfinite(param.grad)).sum().item()) for name, param in model.named_parameters() if param.grad is not None and not torch.isfinite(param.grad).all()]
            if bad_grads:
                print(f"[NaN DEBUG] NON-FINITE GRADIENTS at epoch {epoch + 1}, batch {batch_idx + 1}:")
                for name, count in bad_grads[:20]:
                    print(f"  {name}: {count} non-finite gradient values")
                raise RuntimeError("Non-finite gradients detected after backward.")
            optimizer.step()

            running_loss += loss.item()
            num_batches += 1

            if (batch_idx + 1) % 10 == 0:

                avg_loss = running_loss / num_batches

                process = psutil.Process(os.getpid())
                ram_gb = process.memory_info().rss / (1024 ** 3)

                if DEVICE == "cuda":
                    gpu_allocated = (
                        torch.cuda.memory_allocated()
                        / (1024 ** 3)
                    )
                    gpu_reserved = (
                        torch.cuda.memory_reserved()
                        / (1024 ** 3)
                    )
                else:
                    gpu_allocated = 0.0
                    gpu_reserved = 0.0

                print(
                    f"  Batch {batch_idx + 1}/{len(train_loader)} "
                    f"| Loss: {avg_loss:.4f} "
                    f"| Action: {action_loss.item():.4f} "
                    f"| Activity: {activity_loss.item():.4f} "
                    f"| Aux: {aux_loss.item():.4f} "
                    f"| RAM: {ram_gb:.2f} GB "
                    f"| GPU alloc: {gpu_allocated:.2f} GB "
                    f"| GPU reserved: {gpu_reserved:.2f} GB",
                    flush=True
                )

        epoch_loss = running_loss / max(num_batches, 1)

        print(
            f"[Epoch {epoch + 1}/{num_epochs}] "
            f"Average Loss: {epoch_loss:.4f}"
        )

        # -------------------------------------------------
        # EPOCH ACCURACY (do NOT confuse with loss above)
        # -------------------------------------------------
        def _acc(key):
            c = acc_counters[key]['correct']
            t = acc_counters[key]['total']
            return (100.0 * c / t) if t > 0 else float('nan')

        print(
            f"[Epoch {epoch + 1}/{num_epochs}] Accuracy -- "
            f"Action head0: {_acc('action_head0'):.3f}% | "
            f"Action head1: {_acc('action_head1'):.3f}% | "
            f"Action combined: {_acc('action_combined'):.3f}% || "
            f"Activity head0: {_acc('activity_head0'):.3f}% | "
            f"Activity head1: {_acc('activity_head1'):.3f}% | "
            f"Activity combined: {_acc('activity_combined'):.3f}%"
        )

        if DEVICE == "cuda":

            allocated = torch.cuda.memory_allocated() / 1e6
            reserved = torch.cuda.memory_reserved() / 1e6

            print(
                f"  GPU allocated={allocated:.1f} MB "
                f"reserved={reserved:.1f} MB"
            )


        scheduler.step()

        if stage_mode == "stage1":
            val_loss = evaluate_validation_loss(model, val_loader)
            print(f"[Epoch {epoch + 1}/{num_epochs}] Internal validation loss: {val_loss:.6f}", flush=True)
        else:
            val_loss = float("nan")

        # -------------------------------------------------
        # CHECKPOINT SAVING
        # -------------------------------------------------

        ckpt_dir = getattr(cfg, 'ckpt_dir', '.')
        os.makedirs(ckpt_dir, exist_ok=True)

        if not math.isfinite(epoch_loss):
            print(
                f"WARNING: Epoch {epoch + 1} produced "
                f"NaN/Inf loss ({epoch_loss})."
            )
            print("Checkpoint NOT saved for this epoch.")

        else:

            # -------------------------------------------------
            # CHECK WHETHER THIS IS THE NEW BEST
            # -------------------------------------------------

            if stage_mode == "stage1":
                is_best = val_loss < best_loss
            else:
                # Stage 2 saves the predetermined final epoch.
                is_best = (epoch == num_epochs - 1)

            if is_best:
                best_loss = (
                    val_loss if stage_mode == "stage1" else epoch_loss
                )

                print(
                    f"NEW BEST CHECKPOINT | "
                    f"Epoch {epoch + 1} | "
                    f"Loss {best_loss:.6f}"
                )

            # -------------------------------------------------
            # SAVE LATEST CHECKPOINT
            # -------------------------------------------------

            checkpoint_data = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'loss': epoch_loss,
                'val_loss': val_loss if stage_mode == "stage1" else None,
                'best_loss': best_loss,
                'best_val_loss': best_loss if stage_mode == "stage1" else None,
                'stage_mode': stage_mode,
                'selection_metric': (
                    'internal_validation_loss'
                    if stage_mode == "stage1"
                    else 'predetermined_final_epoch'
                ),
            }

            latest_ckpt_path = os.path.join(
                ckpt_dir,
                'latest_checkpoint.pth'
            )

            torch.save(
                checkpoint_data,
                latest_ckpt_path
            )

            print(
                f"Updated latest checkpoint: "
                f"{latest_ckpt_path}"
            )

            # -------------------------------------------------
            # SAVE BEST CHECKPOINT
            # -------------------------------------------------

            if is_best:

                best_ckpt_path = os.path.join(
                    ckpt_dir,
                    'best_checkpoint.pth'
                )

                torch.save(
                    checkpoint_data,
                    best_ckpt_path
                )

                print(
                    f"Saved best checkpoint: "
                    f"{best_ckpt_path}"
                )

                # -------------------------------------------------
                # TEST EVALUATION
                # -------------------------------------------------
                # TEST evaluation is performed separately.
                # Keeping it outside the training process prevents
                # TEST GPU memory usage from stopping training.

                print(
                    f"Best checkpoint ready for separate TEST "
                    f"evaluation: epoch {epoch + 1}"
                )


            else:

                print(
                    f"Best checkpoint not updated | "
                    f"Current loss={epoch_loss:.6f} | "
                    f"Best loss={best_loss:.6f}"
                )

            # -------------------------------------------------
            # VERIFY LATEST CHECKPOINT
            # -------------------------------------------------

            verify = torch.load(
                latest_ckpt_path,
                map_location='cpu'
            )

            print(
                f"CHECKPOINT VERIFIED: "
                f"epoch={verify['epoch'] + 1}, "
                f"loss={verify['loss']}, "
                f"best_loss={verify.get('best_loss', 'N/A')}"
            )

            del verify
            del checkpoint_data
    print("\n" + "=" * 60)
    print("Training completed.")
    print("=" * 60)


# ─────────────────────────────────────────────────────────────────────────────
# 10. Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("HorNet-GroupFormer Pipeline")
    print("=" * 60)

    # ── Config ────────────────────────────────────────────────────────────
    cfg = load_config(CONFIG_PATH)
    cfg.ckpt_dir = os.environ.get("MAMBA_CKPT_DIR", "./checkpoints_mamba_trial3")
    print(f"\n[Config]  backbone      = {cfg.backbone.type}")
    print(f"          embed_features = {cfg.head.embed_features}")
    print(f"          device         = {DEVICE}")

    # ── Model ─────────────────────────────────────────────────────────────
    print("\n[Model]  Building ModelBuilder …")
    model = build_model(cfg)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"         Parameters : {total_params:,}")

    # ── Data ──────────────────────────────────────────────────────────────
    print("\n[Data]   Building DataLoader (train split) …")
    train_loader = build_dataloader(cfg, split="train")
    print(f"         Dataset length : {len(train_loader.dataset)}")
    print(f"         Batch size     : {train_loader.batch_size}")

    # ── Forward validation ────────────────────────────────────────────────
    print("\n[Eval]   Running 3 no-grad forward-pass batches …")
    validate_forward(model, train_loader, num_batches=3)

    # ── Backward smoke test ───────────────────────────────────────────────
    print("\n[Train]  Backward-pass smoke test …")
#     smoke_test_backward(model, train_loader)

    # ── Actual training ───────────────────────────────────────────────
    print("\n[Train] Starting actual model training …")
    train_model(model, train_loader, cfg)

    # ── Cleanup ───────────────────────────────────────────────────────────
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    print("\n" + "=" * 60)
    print("All checks passed.  Pipeline is ready for training.")
    print("=" * 60)


if __name__ == "__main__":
    main()
