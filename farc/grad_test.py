
"""A2: Test gradient flow for STFF + FARR."""

import argparse

import torch
import torch.nn.functional as F

from .residual import ResidualSTFF


def max_grad(layer):
    grad = layer.weight.grad

    if grad is None:
        return 0.0

    return grad.detach().abs().max().item()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--frames", type=int, default=3)
    parser.add_argument("--size", type=int, default=64)

    args = parser.parse_args()

    torch.manual_seed(2026)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    # 1. Load original pretrained STFF
    model = ResidualSTFF()

    model.load_base_checkpoint(
        args.checkpoint
    )

    model = model.to(device)
    model.train()

    assert not model.base.training
    assert model.correction.training

    assert all(
        not p.requires_grad
        for p in model.base.parameters()
    )

    print("STFF backbone: FROZEN")
    print("Correction CNN: TRAINABLE")

    # 2. Save original STFF parameters
    base_before = [
        p.detach().cpu().clone()
        for p in model.base.parameters()
    ]

    first_conv = model.correction.layers[0]
    last_conv = model.correction.layers[-1]

    first_before = first_conv.weight.detach().clone()
    last_before = last_conv.weight.detach().clone()

    # 3. Prepare synthetic input
    x = torch.rand(
        1,
        args.frames,
        args.size,
        args.size,
        device=device
    )

    with torch.no_grad():
        baseline = model.base(x)

    # Synthetic target for debugging only.
    target = (
        baseline.detach()
        + 0.02
        + 0.01 * (x.unsqueeze(2) - 0.5)
    )

    print("Input shape:", tuple(x.shape))
    print("Target shape:", tuple(target.shape))

    # 4. Capture feature shape before qenet
    feature_shapes = []

    def feature_hook(module, inputs):
        feature_shapes.append(
            tuple(inputs[0].shape)
        )

    handle = model.base.qenet.register_forward_pre_hook(
        feature_hook
    )

    optimizer = torch.optim.Adam(
        model.correction.parameters(),
        lr=1e-3
    )

    first_grad_step2 = 0.0

    try:
        # 5. Perform two optimization steps
        for step in range(1, 3):
            feature_shapes.clear()

            optimizer.zero_grad(
                set_to_none=True
            )

            prediction = model(x)

            loss = F.mse_loss(
                prediction,
                target
            )

            assert torch.isfinite(loss), (
                "Loss is NaN or Inf"
            )

            # Backpropagate through correction CNN
            loss.backward()

            last_gradient = max_grad(last_conv)
            first_gradient = max_grad(first_conv)

            assert len(feature_shapes) == args.frames, (
                "Unexpected qenet call count"
            )

            expected_feature = (
                1, 128, args.size, args.size
            )

            assert all(
                shape == expected_feature
                for shape in feature_shapes
            ), f"Unexpected feature shapes: {feature_shapes}"

            assert all(
                p.grad is None
                for p in model.base.parameters()
            ), "STFF unexpectedly received gradients"

            assert last_gradient > 0, (
                "Correction output layer has no gradient"
            )

            if step == 2:
                first_grad_step2 = first_gradient

            optimizer.step()

            print(f"\n--- Optimization step {step} ---")
            print(f"Loss: {loss.item():.8f}")
            print(
                "First Conv gradient:",
                first_gradient
            )
            print(
                "Last Conv gradient:",
                last_gradient
            )
            print(
                "Captured feature:",
                feature_shapes[0]
            )

    finally:
        handle.remove()

    # 6. Compare parameter changes
    first_change = (
        first_conv.weight.detach() - first_before
    ).abs().max().item()

    last_change = (
        last_conv.weight.detach() - last_before
    ).abs().max().item()

    base_change = max(
        (
            p.detach().cpu() - old
        ).abs().max().item()
        for p, old in zip(
            model.base.parameters(),
            base_before
        )
    )

    print("\n========== A2 RESULTS ==========")
    print("STFF parameter change:", base_change)
    print("First Conv change:", first_change)
    print("Last Conv change:", last_change)

    assert base_change == 0.0, (
        "Frozen STFF weights changed"
    )

    assert last_change > 0.0, (
        "Correction output layer did not update"
    )

    assert first_grad_step2 > 0.0, (
        "No gradient reached first correction layer"
    )

    assert first_change > 0.0, (
        "First correction layer did not update"
    )

    print("\nPASS: A2 gradient test successful.")
    print("STFF remains frozen.")
    print("FARR receives gradients and updates weights.")


if __name__ == "__main__":
    main()
