import sys
sys.path.insert(0, "/home/s_divya2/GroupActivity/HorNet")
import os
import yaml
import torch
from easydict import EasyDict
from thop import profile


def profile_roi_align(input, boxes, output_size=(7, 7), spatial_scale=1.0, aligned=True):
    n = boxes.shape[0]
    c = input.shape[1]
    return torch.nn.functional.adaptive_avg_pool2d(input[:n], output_size)

from group.models import ModelBuilder
import group.models as group_models
group_models.roi_align = profile_roi_align


CONFIG_PATH = "config/cluster_tr/inv3_cluster_sttr_global_w3_b3.yaml"

# ------------------------------------------------------------
# Device
# ------------------------------------------------------------
device = torch.device("cpu")
print("Device:", device)
print("PyTorch:", torch.__version__)
print("CUDA:", torch.version.cuda)

# ------------------------------------------------------------
# Load configuration
# ------------------------------------------------------------
with open(CONFIG_PATH, "r") as f:
    config = yaml.load(f, Loader=yaml.FullLoader)

config = EasyDict(config)

# ModelBuilder expects these attributes to exist
config.checkpoint = None
config.resume = None
config.evaluate = False

# ------------------------------------------------------------
# Build model
# ------------------------------------------------------------
print("\nBuilding model...")

model_config = EasyDict(config.copy())
model_config.update(config.structure)

model = ModelBuilder(model_config)
model = model.to(device)
model.eval()

print("Model built successfully.")

# ------------------------------------------------------------
# Input dimensions from VolleyballDataset / ModelBuilder
# ------------------------------------------------------------
B = 1
T = 7
N = 12

IMG_C = 3
IMG_H = 224
IMG_W = 398

FLOW_C = 2
FLOW_H = 180
FLOW_W = 320

POSE_DIM = 34

# ------------------------------------------------------------
# Dummy inputs
# ------------------------------------------------------------
imgs = torch.randn(
    B, T, IMG_C, IMG_H, IMG_W,
    device=device
)

gt_boxes = torch.rand(
    B, T, N, 4,
    device=device
)

poses = torch.randn(
    B, T, N, 17, 2,
    device=device
)

flows = torch.randn(
    B, T, FLOW_C, FLOW_H, FLOW_W,
    device=device
)

print("\nInput shapes:")
print("imgs      :", imgs.shape)
print("gt_boxes  :", gt_boxes.shape)
print("poses     :", poses.shape)
print("flows     :", flows.shape)

# ------------------------------------------------------------
# Parameter count
# ------------------------------------------------------------
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

print("\n" + "=" * 70)
print("PARAMETER COUNT")
print("=" * 70)
print(f"Total parameters     : {total_params:,}")
print(f"Trainable parameters : {trainable_params:,}")
print(f"Total parameters     : {total_params / 1e6:.4f} M")
print(f"Trainable parameters : {trainable_params / 1e6:.4f} M")

# ------------------------------------------------------------
# FLOPs / MACs
# ------------------------------------------------------------
print("\n" + "=" * 70)
print("STARTING THOP FLOPs PROFILING")
print("=" * 70)

with torch.no_grad():
    macs, params = profile(
        model,
        inputs=(imgs, gt_boxes, poses, flows),
        verbose=False
    )

# THOP reports MACs.
# Conventionally FLOPs ≈ 2 × MACs.
flops = macs * 2

print("\n" + "=" * 70)
print("ORIGINAL GROUPFORMER FLOPs RESULT")
print("=" * 70)

print(f"MACs                 : {macs:,}")
print(f"MACs                 : {macs / 1e9:.4f} G")
print(f"FLOPs                : {flops:,}")
print(f"FLOPs                : {flops / 1e9:.4f} G")
print(f"FLOPs                : {flops / 1e12:.4f} T")
print(f"Parameters (THOP)    : {params:,}")

print("=" * 70)
