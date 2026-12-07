from copy import deepcopy

import torch
from farc.residual import ResidualSTFF
from torch import nn


class FARRv2(ResidualSTFF):
    """Three-frame input [B,T,H,W]; predict the center Y frame [B,1,H,W]."""

    def __init__(self, base_path, a2_path, base_model=None):
        super().__init__(base_model=base_model)
        self.load_base_checkpoint(base_path)
        self.load_correction(a2_path)
        # Keep the original A2 reference even when the active correction is fine-tuned.
        self.a2_reference = deepcopy(self.correction).requires_grad_(False)
        self.gate = nn.Sequential(
            nn.Conv2d(2 * self.base.out_nc + 2, 16, 1),
            nn.ReLU(),
            nn.Conv2d(16, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 1, 1),
            nn.Sigmoid(),
        )
        nn.init.zeros_(self.gate[-2].weight)
        nn.init.zeros_(self.gate[-2].bias)
        self.set_phase("gate")

    def set_phase(self, phase):
        if phase not in ("gate", "joint", "control"):
            raise ValueError(phase)
        self.phase = phase
        self.gate.requires_grad_(phase != "control")
        self.correction.requires_grad_(phase != "gate")
        self.freeze_base()

    def parts(self, x):
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError("Expected [B,3,H,W] in the pilot protocol")
        if self._captured_features is not None:
            raise RuntimeError("Concurrent forwards are not supported")
        self._captured_features = []
        try:
            with torch.no_grad():
                base = self.base(x)
            feats = self._captured_features
        finally:
            self._captured_features = None
        b, t, h, w = x.shape
        if len(feats) != t or tuple(base.shape) != (b, t, 1, h, w):
            raise RuntimeError(
                f"Check the installed STFF wrapper: {len(feats)} features, base {base.shape}"
            )
        i = t // 2
        y = x[:, i : i + 1]
        s = base[:, i]
        feat = feats[i].to(x.device)
        d = self.correction(feat, y)
        m = (
            torch.ones_like(d)
            if self.phase == "control"
            else self.gate(torch.cat((feat, y, s - y), dim=1))
        )
        return s, d, m, feat, y

    def forward(self, x):
        s, d, m, _, _ = self.parts(x)
        return s + m * d
