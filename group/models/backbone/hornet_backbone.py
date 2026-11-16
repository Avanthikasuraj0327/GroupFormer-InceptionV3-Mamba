
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

# NOTE: HorNet repo path must be on sys.path before this module is imported.
# run_hornet_groupformer.py handles this automatically via HORNET_REPO_PATH.
# If you import this module standalone, add the HorNet repo to sys.path first:
#   sys.path.insert(0, "/path/to/HorNet")

from hornet import hornet_large_7x7


class HorNetBackbone(nn.Module):
    """
    HorNet-tiny backbone adapter for GroupFormer.

    Runs the four HorNet stages and produces two feature maps that exactly
    match the shapes GroupFormer's downstream heads expect:

        global_feat   : (B*T) x 768 x 43 x 78   (after 1x1 proj + interpolate)
        imgs_features : (B*T) x 256 x 87 x 157  (after lateral 1x1 + interpolate)
    """

    def __init__(self, config):
        super().__init__()

        self.model = hornet_large_7x7(pretrained=True)

        # HorNet stage references
        self.downsample_layers = self.model.downsample_layers
        self.stages            = self.model.stages

        # Stage-3 output (256 ch) → RoI feature map
        self.lateral_conv = nn.Conv2d(768, 256, kernel_size=1)

        # Stage-4 output (512 ch) → global token (768 ch expected by GroupFormer)
        self.global_proj  = nn.Conv2d(1536, 768, kernel_size=1)

    def forward(self, x):
        # Stem  (stride 4)
        x = self.downsample_layers[0](x)
        x = self.stages[0](x)

        # Stage 2  (stride 8)
        x = self.downsample_layers[1](x)
        x = self.stages[1](x)

        # Stage 3  (stride 16) — tap here for RoI features
        x = self.downsample_layers[2](x)
        x = self.stages[2](x)
        imgs_features = self.lateral_conv(x)

        # Stage 4  (stride 32) — global context
        x = self.downsample_layers[3](x)
        x = self.stages[3](x)
        global_feat = self.global_proj(x)

        # Resize to the exact spatial sizes GroupFormer hard-codes downstream
        global_feat = F.interpolate(
            global_feat, size=(43, 78), mode="bilinear", align_corners=False
        )
        imgs_features = F.interpolate(
            imgs_features, size=(87, 157), mode="bilinear", align_corners=False
        )

        return global_feat, imgs_features