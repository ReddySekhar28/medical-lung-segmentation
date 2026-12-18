"""
Attention U-Net Architecture (Oktay et al., 2018).
Integrates Additive Attention Gates to filter skip connections.
"""
import torch
import torch.nn as nn
from .unet import DoubleConv

class AttentionBlock(nn.Module):
    """
    Additive Attention Gate (Oktay et al., 2018).
    g: Gating signal from coarser scale (decoder)
    x: Skip feature from finer scale (encoder)
    """
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        alpha = self.psi(psi)
        return x * alpha

class AttentionUNet(nn.Module):
    def __init__(self, in_channels=1, num_classes=1, features=None):
        super().__init__()
        if features is None:
            features = [32, 64, 128, 256, 512]
        self.features = features

        # Encoder
        self.inc = DoubleConv(in_channels, features[0])
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(features[0], features[1]))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(features[1], features[2]))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(features[2], features[3]))
        self.down4 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(features[3], features[4]))

        # Decoder & Attention Gates
        self.up1 = nn.ConvTranspose2d(features[4], features[3], kernel_size=2, stride=2)
        self.ag1 = AttentionBlock(F_g=features[3], F_l=features[3], F_int=features[3]//2)
        self.conv_up1 = DoubleConv(features[4], features[3])

        self.up2 = nn.ConvTranspose2d(features[3], features[2], kernel_size=2, stride=2)
        self.ag2 = AttentionBlock(F_g=features[2], F_l=features[2], F_int=features[2]//2)
        self.conv_up2 = DoubleConv(features[3], features[2])

        self.up3 = nn.ConvTranspose2d(features[2], features[1], kernel_size=2, stride=2)
        self.ag3 = AttentionBlock(F_g=features[1], F_l=features[1], F_int=features[1]//2)
        self.conv_up3 = DoubleConv(features[2], features[1])

        self.up4 = nn.ConvTranspose2d(features[1], features[0], kernel_size=2, stride=2)
        self.ag4 = AttentionBlock(F_g=features[0], F_l=features[0], F_int=features[0]//2)
        self.conv_up4 = DoubleConv(features[1], features[0])

        self.outc = nn.Conv2d(features[0], num_classes, kernel_size=1)

    def forward(self, x):
        # Encoder
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        # Decoder with Attention Filtering
        d4 = self.up1(x5)
        x4_attn = self.ag1(g=d4, x=x4)
        d4 = self.conv_up1(torch.cat([x4_attn, d4], dim=1))

        d3 = self.up2(d4)
        x3_attn = self.ag2(g=d3, x=x3)
        d3 = self.conv_up2(torch.cat([x3_attn, d3], dim=1))

        d2 = self.up3(d3)
        x2_attn = self.ag3(g=d2, x=x2)
        d2 = self.conv_up3(torch.cat([x2_attn, d2], dim=1))

        d1 = self.up4(d2)
        x1_attn = self.ag4(g=d1, x=x1)
        d1 = self.conv_up4(torch.cat([x1_attn, d1], dim=1))

        logits = self.outc(d1)
        return logits
