import torch
from collections import Counter

import run_hornet_groupformer_mamba_actual as runner
from group.models import ModelBuilder

print("=" * 65)
print("GROUPFORMER + INCEPTION-V3 + MAMBA MODEL COMPLEXITY")
print("=" * 65)

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU is required for this Mamba profiling run.")

device = torch.device("cuda")
print("Device:", torch.cuda.get_device_name(0))

# Use the same configuration adjustments as the audited runner.
cfg = runner.load_config(runner.CONFIG_PATH)
cfg.head.embed_features = 256
cfg.embed_features = 256

model = ModelBuilder(cfg).to(device).eval()

# Exact parameter counts for the instantiated architecture.
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(
    p.numel() for p in model.parameters() if p.requires_grad
)
mamba_modules = [
    (name, module)
    for name, module in model.named_modules()
    if module.__class__.__name__ == "Mamba"
]

print("\n--- MODEL DETAILS ---")
print("Backbone:", cfg.backbone.type)
print("Head:", cfg.head.type)
print("Mamba modules:", len(mamba_modules))
print(f"Total parameters: {total_params:,}")
print(f"Trainable parameters: {trainable_params:,}")
print(f"Total parameters (millions): {total_params / 1e6:.3f} M")

# Use one real validation batch to match the model's actual input shapes.
loader = runner.build_dataloader(cfg, split="val")
batch = next(iter(loader))
images, bboxes, actions, activities, poses, flows = batch

images = images.to(device)
bboxes = bboxes.to(device)
poses = poses.to(device)
flows = flows.to(device)

print("\n--- INPUT SHAPES ---")
print("RGB images:", tuple(images.shape))
print("Bounding boxes:", tuple(bboxes.shape))
print("Pose:", tuple(poses.shape))
print("Optical flow:", tuple(flows.shape))
print("Batch size:", images.shape[0])

# Verify a forward pass without updating model weights.
with torch.no_grad():
    outputs = model(images, bboxes, poses, flows)

print("\nForward pass: SUCCESS")

# FLOPs profiling. Fused Mamba operations may not all be counted.
try:
    from fvcore.nn import FlopCountAnalysis

    with torch.no_grad():
        analysis = FlopCountAnalysis(
            model, (images, bboxes, poses, flows)
        )
        analysis.tracer_warnings("none")
        analysis.unsupported_ops_warnings(False)
        analysis.uncalled_modules_warnings(False)

        total_flops = analysis.total()
        unsupported = analysis.unsupported_ops()
        by_operator = analysis.by_operator()

    print("\n--- FLOPs PROFILE ---")
    print(f"Profiler-counted FLOPs: {total_flops:,.0f}")
    print(f"Profiler-counted GFLOPs: {total_flops / 1e9:.6f}")
    print("Convention: fvcore FLOP counting")
    print("\nOperator breakdown:")
    for name, value in sorted(
        by_operator.items(), key=lambda item: item[1], reverse=True
    ):
        print(f"  {name}: {value:,.0f}")

    print("\nUnsupported operators:")
    if unsupported:
        for name, count in unsupported.items():
            print(f"  {name}: {count}")
        print(
            "WARNING: FLOPs may be incomplete, especially for fused "
            "Mamba operations. Do not report this as exact total FLOPs."
        )
    else:
        print("None reported by fvcore.")

except Exception as exc:
    print("\nFLOPs profiling failed:", repr(exc))
    print("Parameter counts above are still valid for this model.")

print("\nNo optimizer step or checkpoint write was performed.")
print("=" * 65)
