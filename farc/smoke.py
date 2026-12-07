
"""Diagnostic smoke test for STFF + FARR."""

import argparse
import time

import torch

from .residual import ResidualSTFF


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--frames", type=int, default=3)
    parser.add_argument("--size", type=int, default=64)

    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    model = ResidualSTFF()
    model.load_base_checkpoint(args.checkpoint)
    model = model.to(device).eval()

    x = torch.rand(
        1, args.frames, args.size, args.size,
        device=device
    )

    # Capture STFF output from the SAME FARR forward.
    captured = {}
    delta_max_values = []

    def capture_base(module, inputs, output):
        captured["baseline"] = output.detach().clone()

    def capture_correction(module, inputs, output):
        delta_max_values.append(
            output.detach().abs().max().item()
        )

    base_handle = model.base.register_forward_hook(
        capture_base
    )

    correction_handle = (
        model.correction.register_forward_hook(
            capture_correction
        )
    )

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize()

    try:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        with torch.no_grad():
            # Two standalone forwards to check repeatability.
            first = model.base(x)
            second = model.base(x)

            separate_diff = (
                first - second
            ).abs().max().item()

            synchronize()
            start = time.perf_counter()

            improved = model(x)

            synchronize()
            elapsed = (
                time.perf_counter() - start
            ) * 1000

            same_run_base = captured["baseline"]

            # Compare using exactly the same STFF forward.
            same_run_diff = (
                improved - same_run_base
            ).abs().max().item()

            external_diff = (
                improved - second
            ).abs().max().item()

            delta_max = max(
                delta_max_values,
                default=float("nan")
            )

    finally:
        base_handle.remove()
        correction_handle.remove()

    print("\n========== A1 DIAGNOSTIC ==========")

    print("Input:", tuple(x.shape))
    print("Output:", tuple(improved.shape))

    print(
        "Standalone STFF repeat difference:",
        separate_diff
    )

    print(
        "External vs FARR difference:",
        external_diff
    )

    print(
        "Same-forward baseline difference:",
        same_run_diff
    )

    print(
        "Max absolute CNN correction:",
        delta_max
    )

    params_base = sum(
        p.numel() for p in model.base.parameters()
    )

    params_new = sum(
        p.numel() for p in model.correction.parameters()
    )

    print("STFF parameters:", params_base)
    print("Correction parameters:", params_new)

    print(f"FARR elapsed: {elapsed:.1f} ms")

    if device.type == "cuda":
        vram = (
            torch.cuda.max_memory_allocated()
            / 1024**2
        )
        print(f"Peak VRAM: {vram:.1f} MiB")

    assert improved.shape == (
        1, args.frames, 1, args.size, args.size
    )

    assert same_run_diff < 1e-7, (
        "FARR output differs from its internal STFF baseline"
    )

    assert delta_max == 0.0, (
        "CNN correction must initially produce zero"
    )

    print("\nPASS: FARR correction is initially zero.")

    if external_diff > 1e-6:
        print(
            "NOTE: Separate STFF runs show numerical "
            "differences; investigate reproducibility."
        )


if __name__ == "__main__":
    main()
