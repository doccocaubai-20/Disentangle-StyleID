"""Generate Figure 5 (EN and VI): Illustrative SKSF-A verification pairs at t = 0.30.

Standalone reproducible script reading locked cached vectors and pair manifests
and source images from SKSF-A (no model inference, image retouching, or score
calibration).

Deterministic selection rule (threshold t = 0.30 on all 1,876 locked pairs):
  - Panels 1-3 (Genuine error corrections, StyleID WRONG -> Dual-Branch CORRECT):
    Top-3 pairs with label=1, styleid < 0.30, dual >= 0.30 sorted by descending
    cosine score gain (dual - styleid), tie-broken by pair_id, requiring distinct
    identities and distinct sketch styles.
  - Panel 4 (Impostor rejection with stronger separation, Both CORRECT):
    Top-1 pair with label=0, styleid < 0.30, dual < 0.30 sorted by descending
    score reduction (styleid - dual), tie-broken by pair_id, requiring distinct
    identities and sketch style from Panels 1-3.

Run from any directory:
    python scripts/figures/make_fig5_verification_cases.py [--data-dir PATH] [--images-dir PATH] [--out-dir PATH]
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = REPO_ROOT / 'kiem_chung_data'
DEFAULT_IMAGES = REPO_ROOT / 'SKSF-A_data'
DEFAULT_OUT = REPO_ROOT / 'output' / 'figures'
THRESHOLD = 0.30


def load_sksf_scores(data_dir: Path):
    vectors = {}
    keys = None
    for name in ('styleid', 'disentangle'):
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
    return pairs, scores


def select_verification_cases(pairs: pd.DataFrame, scores: dict):
    y = pairs.label.to_numpy()
    a = (scores['styleid'] >= THRESHOLD) == (y == 1)
    b = (scores['dual'] >= THRESHOLD) == (y == 1)
    counts = {
        'improved': int(np.sum((~a) & b)),
        'both_correct': int(np.sum(a & b)),
        'both_wrong': int(np.sum((~a) & (~b))),
        'degraded': int(np.sum(a & (~b))),
    }

    df = pairs[['pair_id', 'left', 'right', 'label']].copy()
    df['styleid'] = scores['styleid']
    df['dual'] = scores['dual']
    df['styleid_correct'] = a
    df['dual_correct'] = b
    df['id_left'] = df['left'].map(lambda p: Path(p).stem)
    df['id_right'] = df['right'].map(lambda p: Path(p).stem)
    df['style'] = df['right'].map(lambda p: Path(p).parent.name)

    selected = []
    used_ids, used_styles = set(), set()

    imp = df[(~df['styleid_correct']) & df['dual_correct'] & (df['label'] == 1)].copy()
    imp['gain'] = imp['dual'] - imp['styleid']
    imp = imp.sort_values(['gain', 'pair_id'], ascending=[False, True])
    for _, row in imp.iterrows():
        if row['id_left'] in used_ids or row['style'] in used_styles:
            continue
        used_ids.add(row['id_left'])
        used_styles.add(row['style'])
        selected.append({
            'category': 'improved',
            'pair_id': str(row['pair_id']),
            'left': str(row['left']),
            'right': str(row['right']),
            'id_left': str(row['id_left']),
            'id_right': str(row['id_right']),
            'style': str(row['style']),
            'label': int(row['label']),
            'styleid_score': float(row['styleid']),
            'dual_score': float(row['dual']),
            'styleid_correct': bool(row['styleid_correct']),
            'dual_correct': bool(row['dual_correct']),
            'score_delta': float(row['dual'] - row['styleid']),
        })
        if len(selected) == 3:
            break
    assert len(selected) == 3

    neg = df[df['styleid_correct'] & df['dual_correct'] & (df['label'] == 0)].copy()
    neg['drop'] = neg['styleid'] - neg['dual']
    neg = neg.sort_values(['drop', 'pair_id'], ascending=[False, True])
    for _, row in neg.iterrows():
        if row['id_left'] in used_ids or row['id_right'] in used_ids or row['style'] in used_styles:
            continue
        selected.append({
            'category': 'stronger_rejection',
            'pair_id': str(row['pair_id']),
            'left': str(row['left']),
            'right': str(row['right']),
            'id_left': str(row['id_left']),
            'id_right': str(row['id_right']),
            'style': str(row['style']),
            'label': int(row['label']),
            'styleid_score': float(row['styleid']),
            'dual_score': float(row['dual']),
            'styleid_correct': bool(row['styleid_correct']),
            'dual_correct': bool(row['dual_correct']),
            'score_delta': float(row['dual'] - row['styleid']),
        })
        break
    assert len(selected) == 4
    return {'threshold': THRESHOLD, 'counts': counts, 'selected': selected}


def style_label(style_folder: str, vi: bool) -> str:
    num = style_folder.replace('style', '')
    return f'Phong cách {num}' if vi else f'Style {num}'


def render_verification_figure(result: dict, images_dir: Path, out_dir: Path, lang: str) -> None:
    vi = lang == 'vi'
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42})
    fig = plt.figure(figsize=(7.5, 6.5), facecolor='white')

    card_w, card_h = 0.472, 0.445
    x_positions = [0.014, 0.514]
    y_positions = [0.530, 0.055]

    for idx, rec in enumerate(result['selected']):
        row, col = divmod(idx, 2)
        cx, cy = x_positions[col], y_positions[row]
        is_same = rec['label'] == 1

        accent = '#00844a' if is_same else '#1d5c8c'
        card_fc = '#f8fbf9' if is_same else '#f7fafd'
        card_ec = '#b7d9c7' if is_same else '#bfd3e6'

        fig.patches.append(FancyBboxPatch(
            (cx, cy), card_w, card_h,
            boxstyle='round,pad=0.004,rounding_size=0.016',
            transform=fig.transFigure, facecolor=card_fc, edgecolor=card_ec,
            linewidth=1.1, zorder=1,
        ))

        if is_same:
            title = 'Cùng người · Sửa đúng lỗi' if vi else 'Same identity · Error corrected'
            subtitle = f"{rec['pair_id']}  ·  ID {rec['id_left']} ({style_label(rec['style'], vi)})"
        else:
            title = 'Khác người · Từ chối rõ hơn' if vi else 'Different identities · Stronger rejection'
            subtitle = f"{rec['pair_id']}  ·  ID {rec['id_left']} vs. {rec['id_right']} ({style_label(rec['style'], vi)})"

        fig.text(
            cx + card_w / 2, cy + card_h - 0.026, title,
            ha='center', va='center', fontsize=10.1, fontweight='bold', color=accent, zorder=3,
        )
        fig.text(
            cx + card_w / 2, cy + card_h - 0.057, subtitle,
            ha='center', va='center', fontsize=8.8, color='#475569', zorder=3,
        )

        img_w, img_h = 0.212, 0.245
        img_y = cy + 0.122
        for j, (key, _) in enumerate([
            (rec['left'], 'Ảnh chụp' if vi else 'Photo'),
            (rec['right'], style_label(rec['style'], vi)),
        ]):
            ax = fig.add_axes([cx + 0.018 + j * 0.224, img_y, img_w, img_h], zorder=2)
            with Image.open(images_dir / key) as im:
                ax.imshow(im.convert('RGB'))
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.add_patch(Rectangle(
                (0, 0), 1, 1, transform=ax.transAxes, fill=False,
                lw=1.3, edgecolor='#cbd5e1', clip_on=False,
            ))

        s_sid = rec['styleid_score']
        s_dual = rec['dual_score']
        delta = rec['score_delta']
        delta_str = f'+{delta:.3f}' if delta >= 0 else f'{delta:.3f}'

        sid_ok = rec['styleid_correct']
        sid_status = ('ĐÚNG' if sid_ok else 'SAI') if vi else ('CORRECT' if sid_ok else 'WRONG')
        sid_color = '#475569' if sid_ok else '#c43c39'
        sid_bg = '#eef2f6' if sid_ok else '#fdeceb'
        sid_ec = '#cbd5e1' if sid_ok else '#f1b5b2'

        strip_x, strip_w, strip_h = cx + 0.020, card_w - 0.040, 0.046
        y_sid = cy + 0.064
        y_dual = cy + 0.012

        fig.patches.append(FancyBboxPatch(
            (strip_x, y_sid), strip_w, strip_h,
            boxstyle='round,pad=0.002,rounding_size=0.008',
            transform=fig.transFigure, facecolor=sid_bg, edgecolor=sid_ec,
            linewidth=0.9, zorder=2,
        ))
        fig.text(
            strip_x + 0.014, y_sid + strip_h / 2,
            f'StyleID: {s_sid:+.3f}' if s_sid < 0 else f'StyleID: {s_sid:.3f}',
            ha='left', va='center', fontsize=9.6, color='#1e293b', zorder=3,
        )
        fig.text(
            strip_x + strip_w - 0.014, y_sid + strip_h / 2,
            sid_status,
            ha='right', va='center', fontsize=9.4, fontweight='bold', color=sid_color, zorder=3,
        )

        dual_status = 'ĐÚNG' if vi else 'CORRECT'
        fig.patches.append(FancyBboxPatch(
            (strip_x, y_dual), strip_w, strip_h,
            boxstyle='round,pad=0.002,rounding_size=0.008',
            transform=fig.transFigure, facecolor='#e5f5ec', edgecolor='#8fd0ae',
            linewidth=1.1, zorder=2,
        ))
        fig.text(
            strip_x + 0.014, y_dual + strip_h / 2,
            f'Dual-Branch: {s_dual:.3f} ({delta_str})',
            ha='left', va='center', fontsize=9.6, fontweight='bold', color='#0f3d28', zorder=3,
        )
        fig.text(
            strip_x + strip_w - 0.014, y_dual + strip_h / 2,
            dual_status,
            ha='right', va='center', fontsize=9.4, fontweight='bold', color='#007a44', zorder=3,
        )

    footer = (
        'Ngưỡng cosine chung t = 0.30  (cùng người nếu ≥ 0.30; khác người nếu < 0.30)'
        if vi else
        'Shared cosine threshold t = 0.30  (same identity if ≥ 0.30; different if < 0.30)'
    )
    fig.text(0.5, 0.018, footer, ha='center', va='center', fontsize=9.3, color='#334155', style='italic')

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = 'fig5_verification_cases_vi' if vi else 'fig5_verification_cases'
    fig.savefig(out_dir / f'{stem}.pdf', bbox_inches='tight', pad_inches=0.06)
    fig.savefig(out_dir / f'{stem}.png', bbox_inches='tight', pad_inches=0.06, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description='Generate Figure 5 (verification cases).')
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--images-dir', type=Path, default=DEFAULT_IMAGES)
    parser.add_argument('--out-dir', type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    pairs, scores = load_sksf_scores(args.data_dir)
    result = select_verification_cases(pairs, scores)
    for lang in ('en', 'vi'):
        render_verification_figure(result, args.images_dir, args.out_dir, lang)
    print(json.dumps({
        'status': 'ok',
        'out_dir': str(args.out_dir),
        'threshold': result['threshold'],
        'counts': result['counts'],
        'selected': [
            {
                'pair_id': r['pair_id'],
                'category': r['category'],
                'style': r['style'],
                'styleid': round(r['styleid_score'], 4),
                'dual': round(r['dual_score'], 4),
            }
            for r in result['selected']
        ],
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
