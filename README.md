# Disentangle-StyleID: Dual-Branch Fusion of StyleID and Identity Features for Cross-Style Face Recognition

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/doccocaubai-20/Disentangle-StyleID/blob/main/StyleID_Core/03_benchmark/colab/Kiem_Chung_Full_4Models_Colab.ipynb)
[![Checkpoints (Google Drive)](https://img.shields.io/badge/Checkpoints-Google%20Drive-4285F4?logo=googledrive&logoColor=white)](https://drive.google.com/drive/folders/11DPH1P4QDKjiZwaAzJsdigK2AAPQezD1)

Official reference implementation, benchmark scripts, figure-generation scripts, and interactive verification demo for:

> **Disentangle-StyleID: Dual-Branch Fusion of StyleID and Identity Features for Cross-Style Face Recognition**  
> Thanh Nam Nguyen, Quang Huy Le, Binh Minh Do, and Cuong Manh Hoang\*  
> *Posts and Telecommunications Institute of Technology (PTIT), Hanoi, Vietnam*

---

## Overview

Substantial shifts in texture, color, and facial proportions make sketch-to-photo face verification and retrieval challenging for both photographic face encoders and standalone perception-aligned metrics. **Disentangle-StyleID** is a dual-branch cross-style face recognition framework that combines:

1. **Frozen Official StyleID Branch ($768\text{D}$):** The released StyleID encoder of Yun et al. (ACM TOG / SIGGRAPH 2026) producing unit-normalized embeddings $u(x) = \mathrm{Normalize}(f_S(x)) \in \mathbb{R}^{768}$.
2. **Trained Identity Branch — Disentangle ID512 ($512\text{D}$):** A CLIP ViT-L/14 backbone adapted with LoRA ($r=8, \alpha=1$) on `q_proj`, `k_proj`, `v_proj`, and `out_proj`, supervised on StyleBench-S with angular-margin cross-entropy ($\mathcal{L}_{\mathrm{angular}}$), supervised contrastive learning ($\mathcal{L}_{\mathrm{supcon}}$), an auxiliary $256\text{D}$ style head ($\mathcal{L}_{\mathrm{style}}$), and projected orthogonality regularization ($\mathcal{L}_{\mathrm{ortho}}$):
   $$\mathcal{L}_{\mathrm{enc}} = \mathcal{L}_{\mathrm{angular}} + \mathcal{L}_{\mathrm{supcon}} + 0.5\,\mathcal{L}_{\mathrm{style}} + 0.1\,\mathcal{L}_{\mathrm{ortho}}.$$
   After training, compatible tensors from the sequential S6 and pooled A100 checkpoints are merged via equal-weight checkpoint averaging ($\theta_{\mathrm{ID}} = \tfrac{1}{2}\theta_{\mathrm{S6}} + \tfrac{1}{2}\theta_{\mathrm{A100}}$). Only the $512\text{D}$ identity head is retained at inference to produce $v(x) \in \mathbb{R}^{512}$.
3. **Equal-Weight Dual-Branch Fusion ($1280\text{D}$):** At inference, the two unit-normalized branch representations are combined with $\lambda = 0.5$:
   $$d_{0.5}(x) = \left[\sqrt{0.5}\,u(x);\;\sqrt{0.5}\,v(x)\right] \in \mathbb{R}^{1280}, \qquad d_{0.5}(x)^\top d_{0.5}(x') = 0.5\,u(x)^\top u(x') + 0.5\,v(x)^\top v(x').$$

On the locked public **SKSF-A** benchmark (134 identities, 1,072 images, 1,876 verification pairs, 134 gallery photos / 938 queries), Disentangle-StyleID improves **TPR@1% FPR** from **86.89%** to **94.24%** (+7.35 pp) and **Rank-1** sketch-to-photo retrieval from **78.04%** to **88.17%** (+10.13 pp) relative to our matched StyleID rerun, outperforming ArcFace AntelopeV2, AdaFace IR101 (WebFace12M), and ArtFace-Fusion across all reported SKSF-A metrics. On **LFW View 2** (6,000 pairs), it improves TPR@1% FPR from **94.33%** to **98.80%** over the StyleID rerun, while AdaFace IR101 retains the highest photographic verification metrics.

---

## Main Quantitative Results

All numbers below reproduce Tables 1–4 of the submitted manuscript under matched pair/query manifests (**bold** = best, <u>underlined</u> = second-best).

### Table 1. SKSF-A Cross-Style Verification (1,876 Locked Pairs)

| Method | TPR@1% FPR ↑ | Acc@0.3 ↑ | Acc@0.4 ↑ | Acc@0.5 ↑ | AUROC ↑ |
|---|---:|---:|---:|---:|---:|
| ArcFace AntelopeV2 | 76.65% | 66.10% | 55.28% | 50.85% | 0.974164 |
| ArtFace-Fusion | 78.25% | <u>91.95%</u> | 72.76% | 55.01% | 0.987634 |
| AdaFace IR101 WebFace12M | 81.45% | 62.31% | 52.45% | 50.05% | 0.981706 |
| StyleID (rerun) | <u>86.89%</u> | 86.73% | <u>73.51%</u> | <u>60.61%</u> | <u>0.993052</u> |
| **Dual-Branch (Ours)** | **94.24%** | **97.28%** | **91.04%** | **75.64%** | **0.996774** |

### Table 2. SKSF-A Closed-Set Sketch-to-Photo Retrieval (134 Gallery Photos, 938 Queries)

| Method | Rank-1 ↑ | Rank-5 ↑ | MRR ↑ |
|---|---:|---:|---:|
| ArcFace AntelopeV2 | 72.81% | 88.27% | 0.7977 |
| AdaFace IR101 WebFace12M | 76.87% | 90.94% | 0.8288 |
| StyleID (rerun) | 78.04% | 93.82% | 0.8542 |
| ArtFace-Fusion | <u>83.80%</u> | <u>95.42%</u> | <u>0.8916</u> |
| **Dual-Branch (Ours)** | **88.17%** | **98.29%** | **0.9266** |

### Table 3. Ablation Study on SKSF-A

| Configuration | TPR@1% FPR ↑ | Acc@0.3 ↑ | Acc@0.4 ↑ | Acc@0.5 ↑ | AUROC ↑ | Rank-1 ↑ | Rank-5 ↑ | MRR ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ID + Style, no ortho.\* | 77.83% | <u>93.92%</u> | <u>93.39%</u> | <u>86.25%</u> | 0.987676 | 75.59% | 93.39% | 0.8347 |
| Disentangle ID512 | 78.25% | 90.41% | **96.06%** | **92.11%** | 0.991421 | 76.55% | <u>95.31%</u> | 0.8483 |
| StyleID (rerun) | <u>86.89%</u> | 86.73% | 73.51% | 60.61% | <u>0.993052</u> | <u>78.04%</u> | 93.82% | <u>0.8542</u> |
| **Dual-Branch (Ours)** | **94.24%** | **97.28%** | 91.04% | 75.64% | **0.996774** | **88.17%** | **98.29%** | **0.9266** |

*\*`Disentangle ID512`, `StyleID (rerun)`, and `Dual-Branch (Ours)` share the exact same branch checkpoints. The historical `ID + Style, no ortho.` checkpoint uses a single-run pooled training schedule without checkpoint averaging.*

### Table 4. Photographic Face Verification on LFW View 2 (6,000 Pairs, 7,701 Images)

| Method | TPR@1% FPR ↑ | Acc@0.3 ↑ | AUROC ↑ |
|---|---:|---:|---:|
| StyleID (rerun) | 94.33% | <u>97.45%</u> | 0.997133 |
| Dual-Branch (Ours) | <u>98.80%</u> | 96.10% | <u>0.999283</u> |
| **AdaFace IR101 (WebFace12M)** | **99.83%** | **99.82%** | **0.999294** |

> **Note on the Archived Exploratory Hard-Positive Adapter:** Earlier repository revisions included a rank-32 residual Hard-Positive adapter (`lfw_hard_positive_adapter.pt`) applied exclusively to the ID512 branch on LFW (`98.77%` TPR@1%, `97.62%` Acc@0.3, `0.999262` AUROC). To maintain a single unified architecture without dataset-specific post-hoc adapters across SKSF-A and LFW, this adapter was **excluded from the final manuscript**. Its checkpoint, Colab archival row, and optional LFW web-demo mode are retained solely for reproducibility and historical auditability.

---

## Repository Structure

| Path | Description |
|---|---|
| [`StyleID_Core/01_train/`](StyleID_Core/01_train/) | Identity-branch training scripts: pooled A100 BF16 recipe (`train_a100_50.py`), sequential shard trainer (`train_shard_0_den_6.py`), and matched control (`train_no_ortho.py`) |
| [`StyleID_Core/02_soup/`](StyleID_Core/02_soup/) | Equal-weight CPU checkpoint averaging (`model_soup_averaging.py`) merging S6 and A100 checkpoints into `Disentangle ID512` |
| [`StyleID_Core/03_benchmark/colab/`](StyleID_Core/03_benchmark/colab/) | Self-contained GPU Colab notebook (`Kiem_Chung_Full_4Models_Colab.ipynb`) with locked SKSF-A & LFW pair manifests and SHA-256 verification |
| [`StyleID_Core/04_demo/`](StyleID_Core/04_demo/) | FastAPI + React/Ant Design interactive web demo comparing `StyleID` (Yun et al., 2026) and `Dual-Branch` on SKSF-A (Fig. 5) and LFW View 2 |
| [`StyleID_Core/00_docs/`](StyleID_Core/00_docs/) | Archived Colab logs, Google Drive checkpoint guide, and upstream StyleID license/usage documentation |
| [`scripts/baselines/`](scripts/baselines/) | Standalone evaluation scripts for the three external baselines: **ArcFace AntelopeV2**, **AdaFace IR101 (WebFace12M)**, and **ArtFace-Fusion** on SKSF-A and LFW View 2 |
| [`scripts/figures/`](scripts/figures/) | Standalone Matplotlib scripts reproducing **Figures 1–5** (PDF & PNG, EN & VI), including the modular revised Figure 1 architecture diagram |
| [`scripts/metadata/checkpoint_hashes.json`](scripts/metadata/checkpoint_hashes.json) | Pinned Hugging Face revisions, checkpoint SHA-256 checksums, locked pair-list hashes, and verified paper tables |

Vietnamese documentation is also maintained at [`StyleID_Core/README_VI.md`](StyleID_Core/README_VI.md) and [`StyleID_Core/00_docs/TRAIN_VA_TRONG_SO_DRIVE.md`](StyleID_Core/00_docs/TRAIN_VA_TRONG_SO_DRIVE.md).

---

## Reproducibility Guide

### 1. Core GPU Verification on Google Colab

Open [`Kiem_Chung_Full_4Models_Colab.ipynb`](https://colab.research.google.com/github/doccocaubai-20/Disentangle-StyleID/blob/main/StyleID_Core/03_benchmark/colab/Kiem_Chung_Full_4Models_Colab.ipynb) in Google Colab, select a GPU runtime (e.g., T4 or A100), and click **Run all**. The notebook automatically verifies SHA-256 digests of the checkpoints, SKSF-A images (1,072 images, 1,876 pairs), and LFW funneled archive (7,701 images, 6,000 pairs), and recomputes all internal SKSF-A verification, SKSF-A retrieval, and LFW View 2 verification metrics from raw images.

### 2. Training the Identity Branch & Model Soup

```bash
cd StyleID_Core
python -m pip install torch numpy transformers==4.52.0 "huggingface-hub>=0.30.0,<1.0" pillow tqdm scikit-learn

# Pooled A100 BF16 recipe on StyleBench-S shards [1, 2, 4, 5, 6] (2 epochs, batch size 128)
python 01_train/train_a100_50.py --output-dir checkpoints/a100_50

# Historical no-orthogonality control (--ortho-weight 0.0) or matched ortho arm (--ortho-weight 0.1)
python 01_train/train_no_ortho.py --output-dir checkpoints/no_ortho --work-dir runs/no_ortho --ortho-weight 0.0

# Sequential shard trainer (shards 0..6)
python 01_train/train_shard_0_den_6.py --shard 6 --work-dir runs/shard_seq

# Equal-weight checkpoint averaging (S6 & A100 -> Disentangle ID512)
python 02_soup/model_soup_averaging.py --parent-dir checkpoints/parents --output-dir checkpoints/soup
```

### 3. External Baselines (ArcFace, AdaFace, ArtFace-Fusion) & Figures 1–5

See [`scripts/README.md`](scripts/README.md) for complete dependencies, checkpoint checksums, and exact commands:

```bash
# External baselines on locked SKSF-A (Tables 1 & 2)
python scripts/baselines/evaluate_sksfa_arcface_adaface.py --help
python scripts/baselines/evaluate_sksfa_artface.py --help

# External baseline AdaFace IR101 on locked LFW View 2 (Table 4)
python scripts/baselines/evaluate_lfw_adaface.py --help

# Manuscript Figures 1–5 (outputs PDF and PNG)
python scripts/figures/make_fig1_architecture.py --out-dir output/figures
python scripts/figures/make_fig2_dataset_examples.py --images-dir SKSF-A_data --out-dir output/figures
python scripts/figures/make_fig3_roc_comparison.py --data-dir kiem_chung_data --out-dir output/figures
python scripts/figures/make_fig4_retrieval_top5.py --data-dir kiem_chung_data --images-dir SKSF-A_data --out-dir output/figures
python scripts/figures/make_fig5_verification_cases.py --data-dir kiem_chung_data --images-dir SKSF-A_data --out-dir output/figures
```

### 4. Interactive Web Demo

```bash
cd StyleID_Core
python -m pip install -r 04_demo/requirements.txt
python 04_demo/server.py
```

Open [http://localhost:8000](http://localhost:8000) (supports **English / Vietnamese** UI toggle and Light/Dark/System themes, plus `?lang=en` / `?lang=vi`) to compare **StyleID (Yun et al., ACM TOG / SIGGRAPH 2026)** side-by-side against **Dual-Branch** (default, threshold `0.30`) on:
- Four illustrative **SKSF-A** cross-style (photo–sketch) verification pairs from Figure 5 (`sksf-0863`, `sksf-0027`, `sksf-0806`, `sksf-1599`),
- Three **LFW View 2** photographic verification pairs (`lfw-1342`, `lfw-0557`, `lfw-0000`), and
- Arbitrary user-uploaded image pairs.

Local dataset/checkpoint paths can be configured via `StyleID_Core/04_demo/.env` (see [`.env.example`](StyleID_Core/04_demo/.env.example)).

---

## Data, Checkpoints, and Usage Conditions

- **Pretrained checkpoints & hashes:** All released Disentangle-StyleID checkpoints are hosted on [Google Drive](https://drive.google.com/drive/folders/11DPH1P4QDKjiZwaAzJsdigK2AAPQezD1), with verified SHA-256 digests and pinned revisions recorded in [`scripts/metadata/checkpoint_hashes.json`](scripts/metadata/checkpoint_hashes.json) and [`StyleID_Core/MANIFEST.json`](StyleID_Core/MANIFEST.json).
- **Datasets & upstream models:**
  - **StyleID & StyleBench-S:** [`kwanY/styleid`](https://huggingface.co/kwanY/styleid) (rev. `1967c354f339a636e5b3e16ecab3d0075aa27ab1`), [`kwanY/stylebench-s`](https://huggingface.co/datasets/kwanY/stylebench-s) (Yun et al., ACM TOG 2026).
  - **SKSF-A:** [`kwanyun/SKSF-A`](https://github.com/kwanyun/SKSF-A/) (Yun et al., CGF 2024).
  - **LFW View 2:** Official LFW funneled archive (`SHA-256: b47c8422c8cded889dc5a13418c4bc2abbda121092b3533a83306f90d900100a`).
- **Usage & ethical notice:** Upstream StyleID weights and StyleBench-S data are released for **non-commercial research use only**; FFHQ-derived data must not be used for biometric human recognition (see [`StyleID_Core/00_docs/STYLEID_ORIGINAL_README.md`](StyleID_Core/00_docs/STYLEID_ORIGINAL_README.md)).

---

## Citation

If you find this repository or manuscript useful in your research, please cite:

```bibtex
@article{nguyen2026disentanglestyleid,
  title={Disentangle-StyleID: Dual-Branch Fusion of StyleID and Identity Features for Cross-Style Face Recognition},
  author={Nguyen, Thanh Nam and Le, Quang Huy and Do, Binh Minh and Hoang, Cuong Manh},
  institution={Posts and Telecommunications Institute of Technology},
  year={2026}
}
```

Please also cite the foundational StyleID and SKSF-A works:

```bibtex
@article{yun2026styleid,
  title={StyleID: A Perception-Aware Dataset and Metric for Stylization-Agnostic Facial Identity Recognition},
  author={Yun, Kwan and Lee, Changmin and Jeong, Ayeong and Kim, Youngseo and Lee, Seungmi and Noh, Junyong},
  journal={ACM Transactions on Graphics},
  volume={45},
  number={4},
  year={2026},
  doi={10.1145/3811360}
}

@article{yun2024sksfa,
  title={Stylized Face Sketch Extraction via Generative Prior with Limited Data},
  author={Yun, Kwan and Seo, Kanghoon and Seo, Chang Wan and Yoon, Sangwoo and Kim, Seongcheol and Ji, Seunghwan and Ashtari, Amirsaman and Noh, Junyong},
  journal={Computer Graphics Forum},
  volume={43},
  number={2},
  pages={e15045},
  year={2024},
  doi={10.1111/cgf.15045}
}
```
