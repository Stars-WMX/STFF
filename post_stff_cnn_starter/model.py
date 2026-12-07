"""Post-STFF CNN: residual corrector with exactly 1,985 trainable parameters."""
import torch
from torch import nn
from torch.nn import functional as F


class PostSTFFCNN(nn.Module):
    """Input and output are single-channel Y tensors in [0, 1], shape Bx1xHxW."""

    halo = 3  # three 3x3 convolutions; correct halo for tiled inference

    def __init__(self) -> None:
        super().__init__()
        self.head = nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=True)
        self.depthwise = nn.Conv2d(32, 32, kernel_size=3, padding=1,
                                   groups=32, bias=True)
        self.pointwise = nn.Conv2d(32, 32, kernel_size=1, bias=True)
        self.out = nn.Conv2d(32, 1, kernel_size=3, padding=1, bias=True)
        # Initial correction is exactly zero, so output = input at step zero.
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def correction(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.head(x))
        x = self.depthwise(x)
        x = F.relu(self.pointwise(x))
        return self.out(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.correction(x)


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
