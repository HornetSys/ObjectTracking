import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms

class ReIDEncoder(nn.Module):
    """
    Lightweight appearance embedding using a pretrained ResNet18 backbone.
    Output: 512-D L2-normalized vector.
    """
    def __init__(self, device=None):
        super().__init__()
        backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.feature_extractor = nn.Sequential(*list(backbone.children())[:-1])  # Bx512x1x1
        self.proj = nn.Identity()
        self.device = torch.device(device) if device else torch.device("cpu")
        self.to(self.device); self.eval()

        self.tf = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((256, 128)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

    @torch.no_grad()
    def forward(self, x):
        f = self.feature_extractor(x)  # Bx512x1x1
        f = f.view(f.size(0), -1)
        f = self.proj(f)
        f = F.normalize(f, p=2, dim=1)
        return f

    @torch.no_grad()
    def encode_crops(self, crops):
        import numpy as np
        batch = []
        for img in crops:
            if img is None: continue
            if img.ndim != 3 or img.shape[2] != 3: continue
            rgb = img[..., ::-1].copy()   # BGR->RGB
            t = self.tf(rgb)
            batch.append(t)
        if not batch:
            return torch.empty(0, 512, device=self.device)
        x = torch.stack(batch, 0).to(self.device)
        return self.forward(x)
