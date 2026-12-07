
"""Train only the FARC correction branch."""

import argparse
import os

import torch
import yaml

from torch.utils.data import DataLoader

import dataset

from .residual import ResidualSTFF


def charbonnier(pred, target, eps=1e-3):
    return torch.sqrt(
        (pred - target).square() + eps * eps
    ).mean()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        required=True
    )

    parser.add_argument(
        "--config",
        default="train.yml"
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=20
    )

    parser.add_argument(
        "--radius",
        type=int,
        default=2
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4
    )

    parser.add_argument(
        "--save",
        default="exp/farc_only.pth"
    )

    parser.add_argument(
        "--amp",
        action="store_true"
    )

    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    if device.type != "cuda":
        print(
            "WARNING: CUDA unavailable. "
            "Original STFF operators may require CUDA."
        )

    with open(args.config, encoding="utf-8") as fp:
        config = yaml.safe_load(fp)

    train_options = dict(
        config["dataset"]["train"]
    )

    ds_type = train_options["type"]

    train_ds = getattr(
        dataset,
        ds_type
    )(
        opts_dict=train_options,
        radius=args.radius
    )

    loader = DataLoader(
        train_ds,
        batch_size=1,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    model = ResidualSTFF()

    model.load_base_checkpoint(
        args.checkpoint
    )

    model = model.to(device)
    model.train()

    optimizer = torch.optim.Adam(
        model.correction.parameters(),
        lr=args.lr
    )

    scaler = torch.cuda.amp.GradScaler(
        enabled=args.amp and device.type == "cuda"
    )

    os.makedirs(
        os.path.dirname(args.save) or ".",
        exist_ok=True
    )

    step = 0

    while step < args.steps:
        for sample in loader:

            low = sample["lq"].to(
                device,
                non_blocking=True
            )

            gt = sample["gt"].to(
                device,
                non_blocking=True
            )

            if (
                low.ndim != 5
                or gt.ndim != 5
                or low.shape[2] != 1
                or gt.shape[2] != 1
            ):
                raise ValueError(
                    f"Expected Y-only [B,T,1,H,W], "
                    f"got {low.shape}, {gt.shape}"
                )

            low = low[:, :, 0, :, :].contiguous()

            optimizer.zero_grad(
                set_to_none=True
            )

            with torch.cuda.amp.autocast(
                enabled=args.amp and device.type == "cuda"
            ):
                pred = model(low)
                loss = charbonnier(pred, gt)

            scaler.scale(loss).backward()

            scaler.step(optimizer)
            scaler.update()

            step += 1

            if step == 1 or step % 5 == 0:
                if device.type == "cuda":
                    memory = (
                        torch.cuda.max_memory_allocated()
                        / 2**20
                    )
                else:
                    memory = 0

                print(
                    f"step={step} "
                    f"loss={loss.item():.6f} "
                    f"peak_vram_mib={memory:.0f}"
                )

            if step >= args.steps:
                break

    model.save_correction(
        args.save,
        step=step
    )

    print(
        "Saved correction branch:",
        args.save
    )

    print(
        "NOTE: Training loss alone does not prove "
        "PSNR improvement on independent test videos."
    )


if __name__ == "__main__":
    main()
