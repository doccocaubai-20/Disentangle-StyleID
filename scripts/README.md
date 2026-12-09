# Evaluation, Baseline, and Figure Scripts

This directory contains the standalone evaluation scripts for all three external baselines reported in the manuscript (**ArcFace AntelopeV2**, **AdaFace IR101 WebFace12M**, and **ArtFace-Fusion**), the figure-generation scripts for **Figures 1–5**, and the locked checkpoint/protocol metadata (`metadata/checkpoint_hashes.json`). Together with [`StyleID_Core/`](../StyleID_Core/), these files satisfy the *Data and code availability* statement of the paper.

## 1. External Baseline Evaluation (`scripts/baselines/`)

All external baselines are evaluated on the exact same locked SKSF-A (1,876 pairs; 134 gallery photos / 938 queries) and LFW View 2 (6,000 pairs; 7,701 unique images; 10 official folds) protocols embedded in [`StyleID_Core/03_benchmark/colab/Kiem_Chung_Full_4Models_Colab.ipynb`](../StyleID_Core/03_benchmark/colab/Kiem_Chung_Full_4Models_Colab.ipynb).

| Script | Baselines & Benchmark | Reported Paper Tables |
|---|---|---|
| [`evaluate_sksfa_arcface_adaface.py`](baselines/evaluate_sksfa_arcface_adaface.py) | ArcFace AntelopeV2 + AdaFace IR101 (WebFace12M) on SKSF-A | Tables 1 & 2 |
| [`evaluate_sksfa_artface.py`](baselines/evaluate_sksfa_artface.py) | ArtFace-Fusion (CLIP-LoRA + base & tuned IResNet100) on SKSF-A | Tables 1 & 2 |
| [`evaluate_lfw_adaface.py`](baselines/evaluate_lfw_adaface.py) | AdaFace IR101 (WebFace12M) on LFW View 2 (`--face-selection center` default) | Table 4 |
| [`evaluate_lfw_adaface_center.py`](baselines/evaluate_lfw_adaface_center.py) | Incremental center-face re-alignment from a stage-1 `largest` LFW cache | Table 4 (audit) |

### Dependencies

```bash
python -m pip install torch numpy pandas scikit-learn pillow insightface onnxruntime safetensors opencv-python
# Additional dependencies for ArtFace-Fusion:
python -m pip install transformers==4.52.0 peft onnx onnx2torch
```

### Usage Examples

```bash
# 1. ArcFace AntelopeV2 + AdaFace IR101 WebFace12M on SKSF-A
python scripts/baselines/evaluate_sksfa_arcface_adaface.py \
    --sksf-images path/to/SKSF-A_data \
    --models path/to/external_models \
    --work runs/sksfa_baselines \
    --output results/sksfa_arcface_adaface

# 2. ArtFace-Fusion on the same SCRFD-aligned SKSF-A crops
python scripts/baselines/evaluate_sksfa_artface.py \
    --models path/to/artface_models \
    --baseline-output results/sksfa_arcface_adaface \
    --baseline-work runs/sksfa_baselines \
    --antelope path/to/external_models/glintr100.onnx \
    --work runs/sksfa_artface \
    --output results/sksfa_artface

# 3. AdaFace IR101 WebFace12M on LFW View 2 (center-nearest face selection)
python scripts/baselines/evaluate_lfw_adaface.py \
    --models path/to/external_models \
    --archive path/to/lfw-funneled.tgz \
    --work runs/lfw_adaface \
    --output results/lfw_adaface \
    --face-selection center
```

Expected SHA-256 digests for all third-party weights (`antelopev2.zip`, `scrfd_10g_bnkps.onnx`, `glintr100.onnx`, AdaFace `model.safetensors`, ArtFace `Fusion.zip`, and `lfw-funneled.tgz`) are recorded in [`metadata/checkpoint_hashes.json`](metadata/checkpoint_hashes.json).

---

## 2. Manuscript Figure Generation (`scripts/figures/`)

Each figure in the manuscript has an independent script outputting both vector `.pdf` (for LaTeX) and `.png` previews in English and Vietnamese:

| Figure | Script | Required Inputs |
|---|---|---|
| **Fig. 1** | [`make_fig1_architecture.py`](figures/make_fig1_architecture.py) | Self-contained Matplotlib diagram (modular one-module-per-block revision) |
| **Fig. 2** | [`make_fig2_dataset_examples.py`](figures/make_fig2_dataset_examples.py) | `--images-dir` pointing to extracted `SKSF-A_data/` |
| **Fig. 3** | [`make_fig3_roc_comparison.py`](figures/make_fig3_roc_comparison.py) | `--data-dir` with locked SKSF-A `.npz` vectors & LFW score `.csv` files |
| **Fig. 4** | [`make_fig4_retrieval_top5.py`](figures/make_fig4_retrieval_top5.py) | `--data-dir` (locked vectors) + `--images-dir` (`SKSF-A_data/`) |
| **Fig. 5** | [`make_fig5_verification_cases.py`](figures/make_fig5_verification_cases.py) | `--data-dir` (locked vectors & `sksf_pairs.csv`) + `--images-dir` (`SKSF-A_data/`) |

```bash
python scripts/figures/make_fig1_architecture.py --out-dir output/figures
python scripts/figures/make_fig2_dataset_examples.py --images-dir SKSF-A_data --out-dir output/figures
python scripts/figures/make_fig3_roc_comparison.py --data-dir kiem_chung_data --out-dir output/figures
python scripts/figures/make_fig4_retrieval_top5.py --data-dir kiem_chung_data --images-dir SKSF-A_data --out-dir output/figures
python scripts/figures/make_fig5_verification_cases.py --data-dir kiem_chung_data --images-dir SKSF-A_data --out-dir output/figures
```
