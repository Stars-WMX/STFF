
"""Frequency-Aware Residual Correction for STFF.

Research prototype, not the original authors' model.
Place the farc/ folder inside the STFF repository root.
"""

from collections import OrderedDict

import torch
from torch import nn
from torch.nn import functional as F


class FrequencyResidualCorrection(nn.Module):
    """Predict a residual correction from STFF features + edge map."""

    def __init__(self, feature_channels=128, hidden=32):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Conv2d(
                feature_channels + 1,
                hidden,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                hidden,
                hidden,
                kernel_size=3,
                padding=1,
                groups=hidden
            ),

            nn.Conv2d(hidden, hidden, kernel_size=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(hidden, 1, kernel_size=3, padding=1)
        )

        # Start with delta_R = 0.
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

        laplacian = torch.tensor(
            [
                [0., -1., 0.],
                [-1., 4., -1.],
                [0., -1., 0.]
            ],
            dtype=torch.float32
        ).view(1, 1, 3, 3)

        self.register_buffer(
            "laplacian",
            laplacian,
            persistent=False
        )

    def forward(self, features, decoded_frame):
        if decoded_frame.ndim != 4 or decoded_frame.shape[1] != 1:
            raise ValueError(
                "Expected decoded_frame shape [B,1,H,W]"
            )

        edge = F.conv2d(
            F.pad(
                decoded_frame,
                (1, 1, 1, 1),
                mode="replicate"
            ),
            self.laplacian.to(dtype=decoded_frame.dtype)
        )

        combined = torch.cat([features, edge], dim=1)

        return self.layers(combined)


class ResidualSTFF(nn.Module):
    """Wrap frozen STFF_L and add a learnable correction branch.

    Input:  [B,T,H,W]
    Output: [B,T,1,H,W]
    """

    def __init__(self, base_model=None, hidden=32):
        super().__init__()

        if base_model is None:
            from model.STFF_L import STFF_L
            base_model = STFF_L()

        self.base = base_model

        self.correction = FrequencyResidualCorrection(
            feature_channels=2 * self.base.out_nc,
            hidden=hidden
        )

        self._captured_features = None

        self._hook_handle = (
            self.base.qenet.register_forward_pre_hook(
                self._capture_qenet_input
            )
        )

        self.freeze_base()

    def _capture_qenet_input(self, module, args):
        if self._captured_features is not None:
            self._captured_features.append(
                args[0].detach()
            )

    def freeze_base(self):
        self.base.requires_grad_(False)
        self.base.eval()

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        return self

    def load_base_checkpoint(self, checkpoint_path):
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu"
        )

        original_state = checkpoint.get(
            "state_dict",
            checkpoint
        )

        state = OrderedDict(
            (
                k[7:] if k.startswith("module.") else k,
                v
            )
            for k, v in original_state.items()
        )

        self.base.load_state_dict(
            state,
            strict=True
        )

        self.freeze_base()
        return self

    def save_correction(self, path, step=0):
        torch.save(
            {
                "correction": self.correction.state_dict(),
                "step": step
            },
            path
        )

    def load_correction(self, path):
        checkpoint = torch.load(
            path,
            map_location="cpu"
        )

        state = checkpoint.get(
            "correction",
            checkpoint
        )

        self.correction.load_state_dict(
            state,
            strict=True
        )

        return self

    def forward(self, inputs):
        if inputs.ndim != 4:
            raise ValueError(
                "Expected STFF input [B,T,H,W]"
            )

        if self._captured_features is not None:
            raise RuntimeError(
                "Nested or concurrent forward is not supported"
            )

        self._captured_features = []

        try:
            with torch.no_grad():
                baseline = self.base(inputs)

            features = self._captured_features

        finally:
            self._captured_features = None

        b, t, h, w = inputs.shape

        if len(features) != t:
            raise RuntimeError(
                f"Captured {len(features)} features, expected {t}"
            )

        expected_shape = (b, t, 1, h, w)

        if tuple(baseline.shape) != expected_shape:
            raise RuntimeError(
                f"Unexpected STFF output: {baseline.shape}"
            )

        corrections = []

        for i, feat in enumerate(features):
            feat = feat.to(device=inputs.device)

            y_i = inputs[:, i:i + 1, :, :]

            delta_i = self.correction(
                feat,
                y_i
            )

            corrections.append(delta_i)

        delta = torch.stack(
            corrections,
            dim=1
        )

        return baseline + delta
