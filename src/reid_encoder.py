import torch
import torch.nn.functional as F
from torchvision import transforms

FEAT_DIM = 512


class ReIDEncoder:
    """
    OSNet x1.0 Re-ID encoder via torchreid.
    Outputs 512-D L2-normalized features aligned to the input crops list.

    For best accuracy, download Market-1501 pretrained weights from the torchreid
    model zoo and pass: weights_path='osnet_x1_0_market1501.pth'
    https://kaiyangzhou.github.io/deep-person-reid/MODEL_ZOO
    """
    MIN_SIDE = 16

    def __init__(self, device=None, weights_path: str = None):
        self.device = torch.device(device) if device else torch.device("cpu")
        self.model = self._build(weights_path)
        self.model.to(self.device).eval()

        self.tf = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((256, 128)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

    def _build(self, weights_path):
        try:
            import torchreid
        except ImportError as e:
            raise RuntimeError(
                f"torchreid import failed: {e}\n"
                "Install missing deps with: pip install torchreid tensorboard scipy"
            ) from e

        print("[ReID] Building OSNet x1.0...")
        # use_gpu=False: we move to device ourselves after build
        # num_classes=1: classifier head is unused in eval mode, avoids shape-mismatch warnings
        try:
            model = torchreid.models.build_model(
                name="osnet_x1_0",
                num_classes=1,
                pretrained=True,   # downloads ImageNet backbone weights
                loss="softmax",
                use_gpu=False,
            )
        except Exception as e:
            print(f"[ReID] Warning: ImageNet pretrained download failed ({e}). Using random init.")
            model = torchreid.models.build_model(
                name="osnet_x1_0",
                num_classes=1,
                pretrained=False,
                loss="softmax",
                use_gpu=False,
            )

        if weights_path:
            torchreid.utils.load_pretrained_weights(model, weights_path)
            print(f"[ReID] Loaded Re-ID weights from {weights_path}")
        else:
            print("[ReID] No Re-ID weights provided — using ImageNet init.")
            print("[ReID] Download Market-1501 weights for much better Re-ID accuracy:")
            print("[ReID]   https://kaiyangzhou.github.io/deep-person-reid/MODEL_ZOO")

        print("[ReID] OSNet Re-ID encoder ready.")
        return model

    @torch.no_grad()
    def encode_crops(self, crops):
        """
        Always returns shape (len(crops), 512) so detection indices stay aligned.
        Invalid/tiny crops get a zero vector (scores neutrally in cosine distance).
        """
        out = torch.zeros(len(crops), FEAT_DIM, device=self.device)
        valid = [
            (i, c) for i, c in enumerate(crops)
            if c is not None
            and c.ndim == 3
            and c.shape[2] == 3
            and c.shape[0] >= self.MIN_SIDE
            and c.shape[1] >= self.MIN_SIDE
        ]
        if not valid:
            return out

        idxs = [i for i, _ in valid]
        batch = torch.stack([
            self.tf(c[..., ::-1].copy()) for _, c in valid  # BGR → RGB
        ]).to(self.device)

        feats = self.model(batch)
        # Some torchreid versions return (logits, features) even in eval mode
        if isinstance(feats, (tuple, list)):
            feats = feats[-1]

        feats = F.normalize(feats, p=2, dim=1)
        for k, i in enumerate(idxs):
            out[i] = feats[k]
        return out
