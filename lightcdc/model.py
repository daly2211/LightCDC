import torch.nn as nn
from torchvision.models import shufflenet_v2_x0_5
from torchvision.models.shufflenetv2 import ShuffleNet_V2_X0_5_Weights


def build_lightcdc(num_classes=2, pretrained=True, freeze_backbone=True, fc_hidden=512, dropout=0.5):
    weights = ShuffleNet_V2_X0_5_Weights.IMAGENET1K_V1 if pretrained else None
    net = shufflenet_v2_x0_5(weights=weights)

    if freeze_backbone:
        for param in net.parameters():
            param.requires_grad = False

    in_features = net.fc.in_features
    net.fc = nn.Sequential(
        nn.Linear(in_features, fc_hidden),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(fc_hidden, fc_hidden),
        nn.ReLU(),
        nn.BatchNorm1d(fc_hidden),
        nn.Linear(fc_hidden, num_classes),
    )
    return net
