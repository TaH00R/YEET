import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import (
    MobileNet_V3_Small_Weights,
    mobilenet_v3_small,
)


class SeparableConv(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        super().__init__(
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size=3,
                padding=1,
                groups=in_channels,
                bias=False,
            ),
            nn.BatchNorm2d(in_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )


class CenterDetector(nn.Module):
    stride = 4

    def __init__(self, classes=10, pretrained=True):
        super().__init__()

        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None

        features = mobilenet_v3_small(
            weights=weights,
        ).features

        self.stage4 = features[:2]
        self.stage8 = features[2:4]
        self.stage16 = features[4:9]

        self.projection4 = nn.Conv2d(16, 16, 1)
        self.projection8 = nn.Conv2d(24, 16, 1)
        self.projection16 = nn.Conv2d(48, 16, 1)

        self.fusion = nn.Sequential(
            SeparableConv(48, 48),
            SeparableConv(48, 32),
        )

        self.classifier = nn.Conv2d(32, classes, 1)
        self.regressor = nn.Conv2d(32, 4, 1)

        nn.init.constant_(self.classifier.bias, -2.19)

        with torch.no_grad():
            self.regressor.bias.zero_()
            self.regressor.bias[2:].fill_(2.0)

    def forward(self, image):
        features4 = self.stage4(image)
        features8 = self.stage8(features4)
        features16 = self.stage16(features8)

        spatial_size = features4.shape[-2:]

        projected4 = self.projection4(features4)

        projected8 = F.interpolate(
            self.projection8(features8),
            size=spatial_size,
            mode="nearest",
        )

        projected16 = F.interpolate(
            self.projection16(features16),
            size=spatial_size,
            mode="nearest",
        )

        features = self.fusion(
            torch.cat(
                (projected4, projected8, projected16),
                dim=1,
            )
        )

        logits = self.classifier(features)

        geometry = self.regressor(features)

        geometry = torch.cat(
            (
                geometry[:, :2].sigmoid(),
                geometry[:, 2:],
            ),
            dim=1,
        )

        return logits, geometry


def heatmap_loss(logits, target):
    probability = logits.sigmoid().clamp(1e-6, 1 - 1e-6)

    positive_mask = target.eq(1)
    negative_mask = target.lt(1)

    negative_weight = (1 - target).pow(4)

    positive_loss = -probability.log() * (1 - probability).pow(2) * positive_mask

    negative_loss = (
        -(1 - probability).log() * probability.pow(2) * negative_weight * negative_mask
    )

    positives = positive_mask.sum().clamp_min(1)

    return (positive_loss.sum() + negative_loss.sum()) / positives


def geometry_loss(prediction, target, mask):
    loss = F.smooth_l1_loss(
        prediction,
        target,
        reduction="none",
    )

    active = mask.unsqueeze(1)

    return (loss * active).sum() / (mask.sum().clamp_min(1) * 4)


def detection_loss(logits, geometry, targets):
    heatmap, regression, mask = targets

    classification = heatmap_loss(logits, heatmap)
    localization = geometry_loss(
        geometry,
        regression,
        mask,
    )

    total = classification + 2 * localization

    return total, classification, localization
