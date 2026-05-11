import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
import torchvision.datasets as datasets
import torchvision.transforms as T
import torchvision.models as models
import torch.nn.functional as F


def init_last_layer(layer: nn.Linear) -> None:

    device = "cuda" if torch.cuda.is_available() else "cpu"

    max_samples = 8192
    batch_size = 256
    reg = 0.1

    transform = T.Compose([
        T.Resize(224),
        T.ToTensor(),
        T.Normalize(
            (0.5071, 0.4867, 0.4408),
            (0.2675, 0.2565, 0.2761)
        )
    ])

    dataset = datasets.CIFAR100(
        root="./data",
        train=True,
        download=True,
        transform=transform
    )

    indices = torch.randperm(len(dataset))[:max_samples]

    subset = Subset(dataset, indices)

    loader = DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    backbone = models.resnet18(
        weights=models.ResNet18_Weights.IMAGENET1K_V1
    )

    backbone.fc = nn.Identity()

    backbone.eval()
    backbone.to(device)

    d = layer.in_features
    c = layer.out_features

    XtX = torch.zeros(d, d, device=device)
    XtY = torch.zeros(d, c, device=device)

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            feats = backbone(images)
            feats = F.normalize(feats, dim=1)

            y = F.one_hot(
                labels,
                num_classes=c
            ).float()

            XtX += feats.T @ feats
            XtY += feats.T @ y

    eye = torch.eye(d, device=device)

    W = torch.linalg.solve(
        XtX + reg * eye,
        XtY
    )
    W = F.normalize(W, dim=0)

    layer.weight.data.copy_(W.T.cpu())

    nn.init.zeros_(layer.bias)