"""
Vanilla U-Net Architecture (Ronneberger et al., 2015).
Standard baseline implementation for biomedical image segmentation.
"""
import torch
import torch.nn as nn

class DoubleConv(nn.Module):
    """[Conv2d -> BatchNorm -> ReLU] x 2"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)

class UNet(nn.Module):
    """
    Standard 4-stage U-Net.
    Channel scaling: 32 -> 64 -> 128 -> 256 -> 512 (optimized for 6GB VRAM)
    """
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

        # Decoder
        self.up1 = nn.ConvTranspose2d(features[4], features[3], kernel_size=2, stride=2)
        self.conv_up1 = DoubleConv(features[4], features[3])

        self.up2 = nn.ConvTranspose2d(features[3], features[2], kernel_size=2, stride=2)
        self.conv_up2 = DoubleConv(features[3], features[2])

        self.up3 = nn.ConvTranspose2d(features[2], features[1], kernel_size=2, stride=2)
        self.conv_up3 = DoubleConv(features[2], features[1])

        self.up4 = nn.ConvTranspose2d(features[1], features[0], kernel_size=2, stride=2)
        self.conv_up4 = DoubleConv(features[1], features[0])

        self.outc = nn.Conv2d(features[0], num_classes, kernel_size=1)

    def forward(self, x):
        # Contracting path
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        # Expanding path with identity skip connections
        d4 = self.up1(x5)
        d4 = self.conv_up1(torch.cat([x4, d4], dim=1))

        d3 = self.up2(d4)
        d3 = self.conv_up2(torch.cat([x3, d3], dim=1))

        d2 = self.up3(d3)
        d2 = self.conv_up3(torch.cat([x2, d2], dim=1))

        d1 = self.up4(d2)
        d1 = self.conv_up4(torch.cat([x1, d1], dim=1))

        logits = self.outc(d1)
        return logits
