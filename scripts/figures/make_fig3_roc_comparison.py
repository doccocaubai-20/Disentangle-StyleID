"""Generate Figure 3 (EN and VI): Pooled ROC curves on SKSF-A and LFW View 2.

Standalone reproducible script reading locked cached vectors and pair scores
(no training, inference, or score calibration).

Run from any directory:
    python scripts/figures/make_fig3_roc_comparison.py [--data-dir PATH] [--out-dir PATH]
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = REPO_ROOT / 'kiem_chung_data'
DEFAULT_OUT = REPO_ROOT / 'output' / 'figures'

COLORS = {
    'styleid': '#4c78a8',
    'no_ortho': '#9a9a9a',
    'disentangle': '#e69f00',
    'dual': '#009e73',
}
NAMES = {
    'styleid': 'StyleID',
    'no_ortho': 'ID + Style (no ortho.)',
    'disentangle': 'Disentangle ID512',
    'dual': 'Dual-Branch',
}


def load_scores(data_dir: Path):
    vectors = {}
    keys = None
    for name in ('styleid', 'no_ortho', 'disentangle'):
        with np.load(data_dir / f'{name}_sksf_vectors.npz', allow_pickle=False) as z:
            if keys is None:
                keys = z['keys'].copy()
            else:
                assert np.array_equal(keys, z['keys'])
            vectors[name] = z['vectors'].astype(np.float64)
        assert np.max(np.abs(np.linalg.norm(vectors[name], axis=1) - 1)) < 2e-6

    pairs = pd.read_csv(data_dir / 'sksf_pairs.csv')
    assert len(pairs) == 1876 and pairs.label.value_counts().to_dict() == {1: 938, 0: 938}
    lookup = {k: i for i, k in enumerate(keys)}
    a = np.array([lookup[k] for k in pairs.left])
    b = np.array([lookup[k] for k in pairs.right])
    scores = {n: (v[a] * v[b]).sum(1) for n, v in vectors.items()}
    scores['dual'] = 0.5 * (scores['styleid'] + scores['disentangle'])
    y = pairs.label.to_numpy()

    lfw = {}
    frames = {}
    for name in ('styleid', 'no_ortho', 'disentangle'):
        frames[name] = pd.read_csv(data_dir / f'{name}_lfw_scores.csv')
        if name != 'styleid':
            for col in ('pair_id', 'left', 'right', 'label', 'fold'):
                assert frames[name][col].equals(frames['styleid'][col])
        lfw[name] = frames[name].score.to_numpy()
    lfw['dual'] = 0.5 * (lfw['styleid'] + lfw['disentangle'])
    yl = frames['styleid'].label.to_numpy()
    assert len(yl) == 6000 and np.sum(yl) == 3000
    return y, scores, yl, lfw


def plot_roc(y, scores, yl, lfw, out_dir: Path, lang: str) -> None:
    vi = lang == 'vi'
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'pdf.fonttype': 42,
        'font.size': 10,
        'axes.spines.top': False,
        'axes.spines.right': False,
    })
    fig, axes = plt.subplots(2, 2, figsize=(7.5, 7.2), layout='constrained')
    for col, (title, labels, methods) in enumerate([('SKSF-A', y, scores), ('LFW', yl, lfw)]):
        for n, s in methods.items():
            f, t, _ = roc_curve(labels, s, drop_intermediate=False)
            auc = roc_auc_score(labels, s)
            axes[0, col].plot(f, t, color=COLORS[n], lw=1.7, label=f'{NAMES[n]} (AUC {auc:.6f})')
            axes[1, col].step(f, t, where='post', color=COLORS[n], lw=1.7, label=NAMES[n])
        ax = axes[0, col]
        ax.set(xlim=(0, 1), ylim=(0, 1.01), title=f'{title} — ' + ('toàn dải' if vi else 'full range'))
        ax.legend(loc='lower right', fontsize=8.5, frameon=False)
        ax.plot([0, 1], [0, 1], color='#bbb', ls=':', lw=0.8)

        ax = axes[1, col]
        ax.set(xlim=(0, 0.02), ylim=(0.55, 1.005), title=f'{title} — ' + ('vùng FPR thấp' if vi else 'low-FPR region'))
        ax.axvline(0.01, color='#777', ls='--', lw=0.8)
        ax.text(0.0103, 0.57, 'FPR = 1%', fontsize=8, color='#555')
        for row in range(2):
            a = axes[row, col]
            a.set_xlabel('Tỷ lệ chấp nhận nhầm (FPR)' if vi else 'False positive rate (FPR)')
            a.set_ylabel('Tỷ lệ chấp nhận đúng (TPR)' if vi else 'True positive rate (TPR)')
            a.grid(alpha=0.2)
            a.tick_params(labelsize=9)
        axes[1, col].set_xticks([0, 0.005, 0.01, 0.015, 0.02])

    stem = 'fig3_roc_comparison_vi' if vi else 'fig3_roc_comparison'
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f'{stem}.pdf', bbox_inches='tight', pad_inches=0.08)
    fig.savefig(out_dir / f'{stem}.png', bbox_inches='tight', pad_inches=0.08, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description='Generate Figure 3 (ROC comparison).')
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_DATA,
                        help='Directory with locked SKSF-A vectors and LFW pair score CSVs')
    parser.add_argument('--out-dir', type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    y, scores, yl, lfw = load_scores(args.data_dir)
    for lang in ('en', 'vi'):
        plot_roc(y, scores, yl, lfw, args.out_dir, lang)
    print(f'Saved fig3_roc_comparison(.pdf/.png) and _vi to {args.out_dir}')


if __name__ == '__main__':
    main()
