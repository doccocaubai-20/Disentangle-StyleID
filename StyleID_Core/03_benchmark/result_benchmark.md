# Benchmark Results — Disentangle-StyleID

All tables below reproduce the exact numbers reported in the final manuscript:
**Disentangle-StyleID: Dual-Branch Fusion of StyleID and Identity Features for Cross-Style Face Recognition** (Nguyen et al., PTIT).

- Internal models (**StyleID (rerun)**, **ID + Style, no ortho.**, **Disentangle ID512**, and **Dual-Branch (Ours)**) are reproduced end-to-end on GPU from raw images and verified checkpoints via [Kiem_Chung_Full_4Models_Colab.ipynb](colab/Kiem_Chung_Full_4Models_Colab.ipynb).
- External baselines (**ArcFace AntelopeV2**, **AdaFace IR101 WebFace12M**, and **ArtFace-Fusion**) are evaluated on the exact same locked SKSF-A and LFW View 2 pair/query manifests using the scripts in [`scripts/baselines/`](../../scripts/baselines/).
- **Bold** marks the best distinct displayed value per column and <u>underlined</u> marks the second-best value, matching the manuscript tables.

> **Clarification on the Archived Hard-Positive Adapter:** An earlier exploratory rank-32 residual Hard-Positive adapter applied to the ID512 branch on LFW was **excluded from the final manuscript** so that a single unified equal-weight Dual-Branch configuration (`0.5 * StyleID + 0.5 * Disentangle ID512`, no adapter) is evaluated uniformly across both SKSF-A and LFW. Its archived LFW result is documented separately below for reproducibility and auditability.

---

## Table 1. SKSF-A Cross-Style Verification (1,876 Locked Pairs)

134 identities, 1,072 images (1 photo + 7 artist-drawn sketch styles per identity); 938 genuine and 938 impostor pairs.

| Method | TPR@1% FPR ↑ | Acc@0.3 ↑ | Acc@0.4 ↑ | Acc@0.5 ↑ | AUROC ↑ |
|---|---:|---:|---:|---:|---:|
| ArcFace AntelopeV2 | 76.65% | 66.10% | 55.28% | 50.85% | 0.974164 |
| ArtFace-Fusion | 78.25% | <u>91.95%</u> | 72.76% | 55.01% | 0.987634 |
| AdaFace IR101 WebFace12M | 81.45% | 62.31% | 52.45% | 50.05% | 0.981706 |
| StyleID (rerun) | <u>86.89%</u> | 86.73% | <u>73.51%</u> | <u>60.61%</u> | <u>0.993052</u> |
| **Dual-Branch (Ours)** | **94.24%** | **97.28%** | **91.04%** | **75.64%** | **0.996774** |

*TPR@1% is the maximum observed pooled ROC TPR with FPR ≤ 0.01 (without interpolation).*

---

## Table 2. SKSF-A Closed-Set Sketch-to-Photo Retrieval (134 Gallery Photos, 938 Queries)

| Method | Rank-1 ↑ | Rank-5 ↑ | MRR ↑ |
|---|---:|---:|---:|
| ArcFace AntelopeV2 | 72.81% | 88.27% | 0.7977 |
| AdaFace IR101 WebFace12M | 76.87% | 90.94% | 0.8288 |
| StyleID (rerun) | 78.04% | 93.82% | 0.8542 |
| ArtFace-Fusion | <u>83.80%</u> | <u>95.42%</u> | <u>0.8916</u> |
| **Dual-Branch (Ours)** | **88.17%** | **98.29%** | **0.9266** |

---

## Table 3. Ablation Study on SKSF-A

| Configuration | TPR@1% FPR ↑ | Acc@0.3 ↑ | Acc@0.4 ↑ | Acc@0.5 ↑ | AUROC ↑ | Rank-1 ↑ | Rank-5 ↑ | MRR ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ID + Style, no ortho. | 77.83% | <u>93.92%</u> | <u>93.39%</u> | <u>86.25%</u> | 0.987676 | 75.59% | 93.39% | 0.8347 |
| Disentangle ID512 | 78.25% | 90.41% | **96.06%** | **92.11%** | 0.991421 | 76.55% | <u>95.31%</u> | 0.8483 |
| StyleID (rerun) | <u>86.89%</u> | 86.73% | 73.51% | 60.61% | <u>0.993052</u> | <u>78.04%</u> | 93.82% | <u>0.8542</u> |
| **Dual-Branch (Ours)** | **94.24%** | **97.28%** | 91.04% | 75.64% | **0.996774** | **88.17%** | **98.29%** | **0.9266** |

*Disentangle ID512, StyleID (rerun), and Dual-Branch (Ours) use the exact same branch checkpoints. The historical `ID + Style, no ortho.` checkpoint uses a different training schedule without checkpoint averaging.*

---

## Table 4. Photographic Face Verification on LFW View 2 (6,000 Pairs, 7,701 Images)

| Method | TPR@1% FPR ↑ | Acc@0.3 ↑ | AUROC ↑ |
|---|---:|---:|---:|
| StyleID (rerun) | 94.33% | <u>97.45%</u> | 0.997133 |
| Dual-Branch (Ours) | <u>98.80%</u> | 96.10% | <u>0.999283</u> |
| **AdaFace IR101 (WebFace12M)** | **99.83%** | **99.82%** | **0.999294** |

### Internal Standalone Branches (Plotted in Fig. 3) & Archived Exploratory Variant on LFW

| Configuration | TPR@1% FPR ↑ | Acc@0.3 ↑ | AUROC ↑ | 10-Fold Acc ↑ | Status |
|---|---:|---:|---:|---:|---|
| ID + Style, no ortho. | 97.33% | 85.88% | 0.998415 | 98.38% ± 0.54% | Plotted in Fig. 3 |
| Disentangle ID512 | 98.60% | 82.07% | 0.999174 | 98.58% ± 0.34% | Plotted in Fig. 3 |
| Dual-Branch (Ours, no adapter) | 98.80% | 96.10% | 0.999283 | 98.87% ± 0.38% | **Final Manuscript (Table 4)** |
| Dual-Branch + Hard-Positive | 98.77% | 97.62% | 0.999262 | 98.87% ± 0.31% | Archived exploratory (excluded from final paper) |
