"""
Attention-Gated Nested U-Net (Attn-UNet++) with Multi-Scale Deep Supervision.
Novel proposed architecture that integrates Additive Attention Gates at nested skip nodes
and provides dynamic inference-time pruning (L1, L2, L3, L4).
"""
import torch
import torch.nn as nn
from .unet import DoubleConv
from .attn_unet import AttentionBlock

class AttnUNetPlusPlus(nn.Module):
    def __init__(self, in_channels=1, num_classes=1, deep_supervision=True, features=None):
        super().__init__()
        self.deep_supervision = deep_supervision
        if features is None:
            features = [32, 64, 128, 256, 512]
        self.features = features

        self.pool = nn.MaxPool2d(2, 2)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

        # Column 0: Standard Encoder
        self.conv0_0 = DoubleConv(in_channels, features[0])
        self.conv1_0 = DoubleConv(features[0], features[1])
        self.conv2_0 = DoubleConv(features[1], features[2])
        self.conv3_0 = DoubleConv(features[2], features[3])
        self.conv4_0 = DoubleConv(features[3], features[4])

        # Column 1
        self.ag0_1 = AttentionBlock(F_g=features[1], F_l=features[0], F_int=features[0]//2)
        self.conv0_1 = DoubleConv(features[0] + features[1], features[0])

        self.ag1_1 = AttentionBlock(F_g=features[2], F_l=features[1], F_int=features[1]//2)
        self.conv1_1 = DoubleConv(features[1] + features[2], features[1])

        self.ag2_1 = AttentionBlock(F_g=features[3], F_l=features[2], F_int=features[2]//2)
        self.conv2_1 = DoubleConv(features[2] + features[3], features[2])

        self.ag3_1 = AttentionBlock(F_g=features[4], F_l=features[3], F_int=features[3]//2)
        self.conv3_1 = DoubleConv(features[3] + features[4], features[3])

        # Column 2
        self.ag0_2_0 = AttentionBlock(F_g=features[1], F_l=features[0], F_int=features[0]//2)
        self.ag0_2_1 = AttentionBlock(F_g=features[1], F_l=features[0], F_int=features[0]//2)
        self.conv0_2 = DoubleConv(features[0]*2 + features[1], features[0])

        self.ag1_2_0 = AttentionBlock(F_g=features[2], F_l=features[1], F_int=features[1]//2)
        self.ag1_2_1 = AttentionBlock(F_g=features[2], F_l=features[1], F_int=features[1]//2)
        self.conv1_2 = DoubleConv(features[1]*2 + features[2], features[1])

        self.ag2_2_0 = AttentionBlock(F_g=features[3], F_l=features[2], F_int=features[2]//2)
        self.ag2_2_1 = AttentionBlock(F_g=features[3], F_l=features[2], F_int=features[2]//2)
        self.conv2_2 = DoubleConv(features[2]*2 + features[3], features[2])

        # Column 3
        self.conv0_3 = DoubleConv(features[0]*3 + features[1], features[0])
        self.conv1_3 = DoubleConv(features[1]*3 + features[2], features[1])

        # Column 4
        self.conv0_4 = DoubleConv(features[0]*4 + features[1], features[0])

        # Deep Supervision Heads
        self.final1 = nn.Conv2d(features[0], num_classes, kernel_size=1)
        self.final2 = nn.Conv2d(features[0], num_classes, kernel_size=1)
        self.final3 = nn.Conv2d(features[0], num_classes, kernel_size=1)
        self.final4 = nn.Conv2d(features[0], num_classes, kernel_size=1)

    def forward(self, x, prune_level=4):
        # Column 0
        x0_0 = self.conv0_0(x)
        x1_0 = self.conv1_0(self.pool(x0_0))
        x2_0 = self.conv2_0(self.pool(x1_0))
        x3_0 = self.conv3_0(self.pool(x2_0))
        x4_0 = self.conv4_0(self.pool(x3_0))

        # Column 1 with Attention
        up1_0 = self.up(x1_0)
        x0_1 = self.conv0_1(torch.cat([self.ag0_1(g=up1_0, x=x0_0), up1_0], 1))

        up2_0 = self.up(x2_0)
        x1_1 = self.conv1_1(torch.cat([self.ag1_1(g=up2_0, x=x1_0), up2_0], 1))

        up3_0 = self.up(x3_0)
        x2_1 = self.conv2_1(torch.cat([self.ag2_1(g=up3_0, x=x2_0), up3_0], 1))

        up4_0 = self.up(x4_0)
        x3_1 = self.conv3_1(torch.cat([self.ag3_1(g=up4_0, x=x3_0), up4_0], 1))

        if not self.training and prune_level == 1:
            return self.final1(x0_1)

        # Column 2 with Attention
        up1_1 = self.up(x1_1)
        x0_2 = self.conv0_2(torch.cat([
            self.ag0_2_0(g=up1_1, x=x0_0),
            self.ag0_2_1(g=up1_1, x=x0_1),
            up1_1
        ], 1))

        up2_1 = self.up(x2_1)
        x1_2 = self.conv1_2(torch.cat([
            self.ag1_2_0(g=up2_1, x=x1_0),
            self.ag1_2_1(g=up2_1, x=x1_1),
            up2_1
        ], 1))

        up3_1 = self.up(x3_1)
        x2_2 = self.conv2_2(torch.cat([
            self.ag2_2_0(g=up3_1, x=x2_0),
            self.ag2_2_1(g=up3_1, x=x2_1),
            up3_1
        ], 1))

        if not self.training and prune_level == 2:
            return self.final2(x0_2)

        # Column 3
        up1_2 = self.up(x1_2)
        x0_3 = self.conv0_3(torch.cat([x0_0, x0_1, x0_2, up1_2], 1))

        up2_2 = self.up(x2_2)
        x1_3 = self.conv1_3(torch.cat([x1_0, x1_1, x1_2, up2_2], 1))

        if not self.training and prune_level == 3:
            return self.final3(x0_3)

        # Column 4
        up1_3 = self.up(x1_3)
        x0_4 = self.conv0_4(torch.cat([x0_0, x0_1, x0_2, x0_3, up1_3], 1))
        output4 = self.final4(x0_4)

        if self.training and self.deep_supervision:
            output1 = self.final1(x0_1)
            output2 = self.final2(x0_2)
            output3 = self.final3(x0_3)
            return [output1, output2, output3, output4]
        else:
            return output4
