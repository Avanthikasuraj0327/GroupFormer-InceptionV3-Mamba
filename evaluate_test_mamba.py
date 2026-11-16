import torch
from collections import defaultdict

import run_hornet_groupformer_mamba_actual as runner

CHECKPOINT = "checkpoints_mamba_stage1/best_checkpoint.pth"

def main():
    cfg = runner.load_config(runner.CONFIG_PATH)
    model = runner.build_model(cfg).to(runner.DEVICE)

    ckpt = torch.load(CHECKPOINT, map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    cfg.dataset.val.seqs = [4, 5, 9, 11, 14, 20, 21, 25, 29, 34, 35, 37, 43, 44, 45, 47]
    loader = runner.build_dataloader(cfg, split="val")

    action_correct = [0, 0, 0]
    activity_correct = [0, 0, 0]
    action_total = 0
    activity_total = 0

    with torch.inference_mode():
        for batch in loader:
            images, bboxes, actions, activities, poses, flows = batch
            images = images.to(runner.DEVICE)
            bboxes = bboxes.to(runner.DEVICE)
            actions = actions.to(runner.DEVICE).long()
            activities = activities.to(runner.DEVICE).long()
            poses = poses.to(runner.DEVICE)
            flows = flows.to(runner.DEVICE)

            action_outputs, activity_outputs, _ = model(
                images, bboxes, poses, flows
            )

            action_targets = torch.mode(actions, dim=1).values.reshape(-1)
            action_probs = [
                torch.softmax(out.reshape(action_targets.numel(), -1), dim=1)
                for out in action_outputs
            ]
            action_preds = [p.argmax(dim=1) for p in action_probs]
            action_preds.append((action_probs[0] + action_probs[1]).argmax(dim=1))

            for i, pred in enumerate(action_preds):
                action_correct[i] += (pred == action_targets).sum().item()
            action_total += action_targets.numel()

            activity_targets = activities.reshape(-1).long()
            activity_probs = [
                torch.softmax(out.reshape(-1, out.shape[-1]), dim=1)
                for out in activity_outputs
            ]
            activity_preds = [p.argmax(dim=1) for p in activity_probs]
            activity_preds.append(
                (activity_probs[0] + activity_probs[1]).argmax(dim=1)
            )

            for i, pred in enumerate(activity_preds):
                activity_correct[i] += (pred == activity_targets).sum().item()
            activity_total += activity_targets.numel()

    print("\nOFFICIAL 16-SEQUENCE TEST RESULTS")
    print("Checkpoint:", CHECKPOINT)
    print("Checkpoint epoch index:", ckpt.get("epoch"))
    print("Checkpoint validation loss:", ckpt.get("val_loss"))
    print("Validation samples:", len(loader.dataset))
    print("\nAction accuracy:")
    for name, correct in zip(
        ["Head 0", "Head 1", "Combined"],
        action_correct
    ):
        print(f"  {name}: {100 * correct / max(action_total, 1):.2f}%")

    print("\nActivity accuracy:")
    for name, correct in zip(
        ["Head 0", "Head 1", "Combined"],
        activity_correct
    ):
        print(f"  {name}: {100 * correct / max(activity_total, 1):.2f}%")

if __name__ == "__main__":
    main()
