"""Generate Figure 4 (EN and VI): Top-5 sketch-to-photo retrieval on SKSF-A.

Standalone reproducible script. Selects the two top-1 correction queries with
StyleID rank > 5 and Dual-Branch rank == 1 having the largest StyleID rank drop
across distinct identities and sketch styles (tie-broken by numeric ID and style).

Run from any directory:
    python scripts/figures/make_fig4_retrieval_top5.py [--data-dir PATH] [--images-dir PATH] [--out-dir PATH]
"""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = REPO_ROOT / 'kiem_chung_data'
DEFAULT_IMAGES = REPO_ROOT / 'SKSF-A_data'
DEFAULT_OUT = REPO_ROOT / 'output' / 'figures'
NAMES = {'styleid': 'StyleID', 'dual': 'Dual-Branch'}


def draw_image(ax, images_dir: Path, key: str, truth=None) -> None:
    with Image.open(images_dir / key) as im:
        ax.imshow(im.convert('RGB'))
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if truth is not None:
        ax.add_patch(Rectangle(
            (0, 0), 1, 1, transform=ax.transAxes, fill=False, lw=4,
            edgecolor='#00844a' if truth else '#c43c39', clip_on=False,
        ))


def main() -> None:
    parser = argparse.ArgumentParser(description='Generate Figure 4 (top-5 retrieval).')
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--images-dir', type=Path, default=DEFAULT_IMAGES)
    parser.add_argument('--out-dir', type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    vectors = {}
    keys = None
    for name in ('styleid', 'disentangle'):
        with np.load(args.data_dir / f'{name}_sksf_vectors.npz', allow_pickle=False) as z:
            if keys is None:
                keys = z['keys'].copy()
            else:
                assert np.array_equal(keys, z['keys'])
            vectors[name] = z['vectors'].astype(np.float64)

    ids = np.array([Path(k).stem for k in keys])
    gallery = np.flatnonzero(np.char.startswith(keys, 'Photo/'))
    query = np.flatnonzero(~np.char.startswith(keys, 'Photo/'))
    assert len(gallery) == 134 and len(query) == 938 and len(set(ids[gallery])) == 134

    matrices = {n: v[query] @ v[gallery].T for n, v in vectors.items()}
    matrices['dual'] = 0.5 * (matrices['styleid'] + matrices['disentangle'])
    orders = {n: np.argsort(-s, axis=1, kind='stable') for n, s in matrices.items()}
    ranks = {n: np.argmax(ids[gallery][order] == ids[query, None], axis=1) + 1 for n, order in orders.items()}

    a, b = ranks['styleid'], ranks['dual']
    eligible = np.flatnonzero((a > 5) & (b == 1))
    styles = np.array([Path(k).parent.name for k in keys[query]])
    ordered = sorted(eligible, key=lambda i: (-a[i], int(ids[query[i]]), styles[i]))

    selected = []
    used_ids, used_styles = set(), set()
    for ix in ordered:
        identity, style = str(ids[query[ix]]), str(styles[ix])
        if identity in used_ids or style in used_styles:
            continue
        used_ids.add(identity)
        used_styles.add(style)
        rec = {
            'query': str(keys[query[ix]]),
            'identity': identity,
            'style': style,
            'styleid_rank': int(a[ix]),
            'dual_rank': int(b[ix]),
            'top5': {},
        }
        for name in ('styleid', 'dual'):
            rec['top5'][name] = [
                {
                    'key': str(keys[gallery[j]]),
                    'score': float(matrices[name][ix, j]),
                    'correct': bool(ids[gallery[j]] == identity),
                }
                for j in orders[name][ix, :5]
            ]
        selected.append(rec)
        if len(selected) == 2:
            break
    assert len(selected) == 2

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'font.size': 10})
    for lang in ('en', 'vi'):
        vi = lang == 'vi'
        fig = plt.figure(figsize=(7.5, 6.5), layout='constrained')
        for panel, rec in zip(fig.subfigures(2, 1, hspace=0.07), selected):
            rank_label = 'Hạng đúng' if vi else 'True rank'
            panel.suptitle(
                f"ID {rec['identity']}  ·  {rank_label} {rec['styleid_rank']} → 1",
                fontsize=15, fontweight='bold', color='#174834',
            )
            axes = panel.subplots(2, 6)
            for row, name in enumerate(('styleid', 'dual')):
                ax = axes[row, 0]
                draw_image(ax, args.images_dir, rec['query'])
                ax.set_ylabel(NAMES[name], fontsize=11, fontweight='bold')
                if row == 0:
                    ax.set_title('Truy vấn' if vi else 'Query', fontsize=12)
                ax.set_xlabel(f"ID {rec['identity']}", fontsize=11)
                for col, item in enumerate(rec['top5'][name], 1):
                    ax = axes[row, col]
                    draw_image(ax, args.images_dir, item['key'], item['correct'])
                    if row == 0:
                        ax.set_title(f'Top-{col}', fontsize=12)
                    ax.set_xlabel(f"ID {Path(item['key']).stem}\n{item['score']:.3f}", fontsize=11)
        stem = 'fig4_retrieval_top5_vi' if vi else 'fig4_retrieval_top5'
        fig.savefig(out_dir / f'{stem}.pdf', bbox_inches='tight', pad_inches=0.08)
        fig.savefig(out_dir / f'{stem}.png', bbox_inches='tight', pad_inches=0.08, dpi=180)
        plt.close(fig)

    print(json.dumps({
        'status': 'ok',
        'out_dir': str(out_dir),
        'selected': [
            {'query': r['query'], 'styleid_rank': r['styleid_rank'], 'dual_rank': r['dual_rank']}
            for r in selected
        ],
    }, ensure_ascii=False))


if __name__ == '__main__':
    main()
