# STFF Residual Refinement (FARR)

Ongoing academic research into CNN-based residual refinement and post-processing for compressed video restoration. This research branch extends the original STFF implementation; it is not an official STFF release. See [upstream README](README.upstream.md) and the original license.

## Approach

Compressed frames -> pretrained STFF_L -> restored Y frame S -> residual CNN R(S) -> S + R(S).

- FARR v1: feature/edge-guided residual correction and no-edge ablation.
- FARR v2: adaptive gating and regional supervision, with fixed-gate and oracle comparisons.
- Post-processing CNN: train on cached pairs of STFF-restored and ground-truth Y frames, keeping the backbone fixed.
- D7: 10 convolutional layers, 32/64 feature channels (74,593/296,641 trainable parameters), halo-aware cropping, SHA-256-verified checkpoint/resume.

## Data and evaluation

The saved Colab manifest check reports 25 training videos and 6,057 frame/tile rows (not 6,057 independent frames), with 1,255 validation frames across four videos. MFQEv2 and LDVv2 are used. Compression settings may differ across datasets. Results below are validation, not independent test results. The metric is pooled-SSE PSNR-Y.

| Experiment | Best step | STFF baseline (dB) | CNN (dB) | Delta (dB) |
|---|---:|---:|---:|---:|
| D6 | 1000 | 31.73606783 | 31.73855263 | +0.00248480 |
| D7.1 | 1000 | 31.73606783 | 31.73687969 | +0.00081185 |
| D7.2 | 300 | 31.73606783 | 31.73660244 | +0.00053461 |
| D7.3a | 1000 | 31.73606783 | 31.73827858 | +0.00221075 |

![D7 validation curves](figures/d7_validation.png)

These improvements are very small and do not establish consistent improvement or generalization. D6 and D7 differ in training conditions; comparisons are descriptive, not a pure capacity ablation.

See [validation summary](results/validation_summary.csv), historical local runs and [original Colab evidence](results/cloud_runs/). D7.1, D7.2 and D7.3a each have validation logs through 10,000 training steps. The D7.3b notebook is included as an experiment setup, not a verified completed result. The five source files identified in the three D7 main-run configurations match the supplied source SHA-256 hashes.

## Repository layout

- `farc/`: FARR v1 research code.
- `farr_v2/`: gating, regional supervision and evaluation.
- `post_stff_cnn_starter/`: cached-data training, baseline post-CNN and D7 patch.
- `notebooks/`: historical Colab notebooks (saved outputs retained; Colab metadata removed; D7 inventory/export cells removed in the curated notebook).
- `exp/` and `post_stff_cnn_starter/runs/`: historical local metrics and configurations (no weights).
- `results/`: original cloud CSV/JSON/logs and selected historical summaries, not newly executed results.

## Running the code

For a standalone synthetic smoke check of the post-processing CNN (no real data needed):

```bash
cd post_stff_cnn_starter
pip install -r requirements.txt
python d7_train.py smoke --device cpu
```

This command is documented by the original D7 patch; the curated snapshot has not been executed. Real-data training requires the original manifests, cached STFF/RAW pairs, and the appropriate environment. The historical notebook assumes a private Google Drive backup layout; it is evidence, not a one-click public demo. Some historical scripts/configurations contain workspace-specific paths; adapt these to your environment. Do not modify the source when trying to resume existing source-hash-verified checkpoints.

FARR v1/v2 and STFF cache generation additionally require the upstream STFF code, its dependencies, and compatible pretrained weights. The research folders are intended to sit at the upstream repository root (keep module names). See the historical module README files and D7_README.md. Do not use untrusted checkpoint files.

## Upstream attribution and release status

Based on STFF: Spatio-Temporal and Frequency Fusion for Video Compression Artifact Removal, IEEE Transactions on Broadcasting (2025).
Original implementation: https://github.com/Stars-WMX/STFF

The upstream license in the supplied archive is Apache-2.0. The research overlay does not replace upstream backbone source or weights. All third-party contributions remain subject to their original terms. Permission and licensing for the research additions and results must be confirmed by the researcher/group before public release. No new license is assigned here.

Datasets, checkpoints, raw video, cache and original backup archives are intentionally excluded. Before publishing, review source ownership, historical paths, notebook outputs and configuration files for private information.
