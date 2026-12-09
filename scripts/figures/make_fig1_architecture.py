"""Generate Figure 1 (EN and VI): Disentangle-StyleID training and dual-branch inference.

Modular block diagram combining:
  - Explicit visual legend distinguishing processing Modules (solid tinted boxes)
    from Data / Features (dashed white boxes).
  - Strictly one module per block across both Panel (a) training and Panel (b)
    dual-branch inference.
  - Dashed training optimization frame feeding trained weights into S6 & A100
    weight averaging, matching Equations (1)-(7) of the manuscript.

Standalone reproducible script. Run from any directory:
    python scripts/figures/make_fig1_architecture.py [--out-dir PATH]
"""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO_ROOT / 'output' / 'figures'


def build_architecture(out_dir: Path, language: str = 'en') -> None:
    vi = language == 'vi'
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'pdf.fonttype': 42,
        'mathtext.fontset': 'dejavusans',
    })
    fig, ax = plt.subplots(figsize=(12.4, 5.9))
    ax.set(xlim=(0, 122), ylim=(0, 58))
    ax.axis('off')

    t = {
        'panel_a': '(a) Huấn luyện nhánh danh tính' if vi else '(a) Training the Identity Branch',
        'leg_mod': 'Module' if vi else 'Module',
        'leg_data': 'Dữ liệu / Đặc trưng' if vi else 'Data / Feature',
        'data': 'StyleBench-S\n(Ảnh & Nhãn)' if vi else 'StyleBench-S\n(Images & Labels)',
        'train_box': (
            'Huấn luyện checkpoint S6 & A100 (tối ưu bằng hàm mất mát)'
            if vi else 'Train S6 & A100 checkpoints (optimize via losses)'
        ),
        'backbone_tr': 'CLIP ViT-L/14\n+ LoRA (r=8, α=1)',
        'id_head_tr': 'Đầu danh tính\n(ID Head, 512D)' if vi else 'ID Head\n(512D)',
        'style_head_tr': 'Đầu phong cách\n(Style Head, 256D)' if vi else 'Style Head\n(256D)',
        'id_feat_tr': (
            'Đặc trưng danh tính\n' + r'$z_i$ (512D, L2-norm)'
            if vi else 'ID Feature\n' + r'$z_i$ (512D, L2-norm)'
        ),
        'style_feat_tr': (
            'Đặc trưng phong cách\n' + r'$z_s$ (256D, L2-norm)'
            if vi else 'Style Feature\n' + r'$z_s$ (256D, L2-norm)'
        ),
        'loss_id': r'$\mathcal{L}_{\mathrm{angular}} + \mathcal{L}_{\mathrm{supcon}}$',
        'loss_ortho': r'$0.1\,\mathcal{L}_{\mathrm{ortho}}$',
        'loss_style': r'$0.5\,\mathcal{L}_{\mathrm{style}}$',
        'trained_w': 'Trọng số\nđã train' if vi else 'Trained\nweights',
        'soup': 'Trung bình trọng số\n(S6 & A100 Soup)' if vi else 'Weight Averaging\n(S6 & A100 Soup)',
        'load': (
            'Nạp trọng số trung bình (giữ backbone + đầu danh tính; bỏ đầu phong cách)'
            if vi else 'Load averaged weights (keep backbone + ID head; discard style head)'
        ),
        'panel_b': '(b) Suy luận hai nhánh' if vi else '(b) Dual-Branch Inference',
        'input': 'Chân dung\nđầu vào ' + r'($x$)' if vi else 'Input\nPortrait ' + r'($x$)',
        'backbone_inf': 'CLIP ViT-L/14\n+ LoRA (Cố định)' if vi else 'CLIP ViT-L/14\n+ LoRA (Frozen)',
        'id_head_inf': 'Đầu danh tính\n(512D, Cố định)' if vi else 'ID Head\n(512D, Frozen)',
        'id_feat_inf': (
            'Đặc trưng danh tính\n' + r'$v(x)$ (512D, L2-norm)'
            if vi else 'ID Feature\n' + r'$v(x)$ (512D, L2-norm)'
        ),
        'styleid_enc': (
            'Bộ mã hóa StyleID\n(Cố định, Yun và cộng sự)'
            if vi else 'StyleID Encoder\n(Frozen, Yun et al.)'
        ),
        'styleid_feat': (
            'Đặc trưng StyleID\n' + r'$u(x)$ (768D, L2-norm)'
            if vi else 'StyleID Feature\n' + r'$u(x)$ (768D, L2-norm)'
        ),
        'fusion': 'Kết hợp đều\ntrọng số (λ = 0.5)' if vi else 'Equal-Weight\nFusion (λ = 0.5)',
        'fused_feat': (
            'Đặc trưng kết hợp\n' + r'$d_{0.5}(x)$ (1280D)'
            if vi else 'Fused Feature\n' + r'$d_{0.5}(x)$ (1280D)'
        ),
    }

    def panel(y: float, height: float, title: str) -> None:
        ax.add_patch(FancyBboxPatch(
            (0.8, y), 120.4, height, boxstyle='round,pad=0.2,rounding_size=1.4',
            facecolor='#fbfcfd', edgecolor='#cbd5e1', linewidth=1.0, zorder=1,
        ))
        ax.text(2.8, y + height - 2.0, title, fontsize=11.0, weight='bold',
                color='#0f172a', va='center', zorder=2)

    def module_box(x: float, y: float, w: float, h: float, label: str, fc: str,
                   ec: str, lw: float = 1.3, fs: float = 9.2) -> None:
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle='round,pad=0.12,rounding_size=1.0',
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
        ))
        ax.text(x + w / 2, y + h / 2, label, color='#0f172a',
                va='center', ha='center', fontsize=fs, weight='bold',
                linespacing=1.32, zorder=4)

    def feature_box(x: float, y: float, w: float, h: float, label: str,
                    ec: str = '#475569', lw: float = 1.2, fs: float = 8.8) -> None:
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle='round,pad=0.12,rounding_size=1.0',
            facecolor='#ffffff', edgecolor=ec, linewidth=lw, linestyle='--', zorder=3,
        ))
        ax.text(x + w / 2, y + h / 2, label, color='#1e293b',
                va='center', ha='center', fontsize=fs, weight='normal',
                linespacing=1.30, zorder=4)

    def arrow(start: tuple[float, float], end: tuple[float, float],
              color: str = '#334155', lw: float = 1.35, ls: str = '-', style: str = '-|>') -> None:
        ax.annotate('', xy=end, xytext=start, arrowprops={
            'arrowstyle': style, 'color': color, 'lw': lw, 'ls': ls,
            'mutation_scale': 11.5, 'shrinkA': 1.2, 'shrinkB': 1.2,
        }, zorder=5)

    # Color palette (clean academic pastels)
    blue_fc, blue_ec = '#dcecf8', '#3b73a5'
    green_fc, green_ec = '#ddf2e4', '#2e7d52'
    coral_fc, coral_ec = '#fbe4e2', '#b8544f'
    gold_fc, gold_ec = '#fcf1d1', '#a87a12'
    purple_fc, purple_ec = '#ede2f8', '#6e4499'
    loss_green = '#1b8a5a'

    # ── Panel (a): Training the Identity Branch ──────────────────────────────
    panel(30.8, 26.4, t['panel_a'])

    # Legend (top-right inside Panel a)
    leg_x1 = 83.2 if vi else 87.2
    leg_x2 = 97.4 if vi else 101.6
    ax.add_patch(FancyBboxPatch(
        (leg_x1, 54.0), 3.6, 1.8, boxstyle='round,pad=0.08,rounding_size=0.5',
        facecolor=blue_fc, edgecolor=blue_ec, linewidth=1.2, zorder=3,
    ))
    ax.text(leg_x1 + 4.5, 54.9, t['leg_mod'], fontsize=8.8, color='#334155', va='center', zorder=4)
    ax.add_patch(FancyBboxPatch(
        (leg_x2, 54.0), 3.6, 1.8, boxstyle='round,pad=0.08,rounding_size=0.5',
        facecolor='#ffffff', edgecolor='#475569', linewidth=1.1, linestyle='--', zorder=3,
    ))
    ax.text(leg_x2 + 4.5, 54.9, t['leg_data'], fontsize=8.8, color='#334155', va='center', zorder=4)

    # Data input
    feature_box(2.4, 38.2, 15.2, 8.2, t['data'], ec='#475569', fs=8.9)

    # Dashed optimization frame
    ax.add_patch(FancyBboxPatch(
        (20.4, 32.3), 71.8, 20.1, boxstyle='round,pad=0.15,rounding_size=1.2',
        facecolor='#f4faf6', edgecolor='#95b5a2', linewidth=1.05, linestyle='--', zorder=2,
    ))
    ax.text(56.3, 51.0, t['train_box'], fontsize=8.7, style='italic',
            color='#3a614b', ha='center', va='center', zorder=3)

    # Inside training frame: Backbone -> [ID Head, Style Head] -> [z_i, z_s] -> losses
    module_box(22.2, 37.9, 17.8, 8.2, t['backbone_tr'], blue_fc, blue_ec, fs=8.9)
    module_box(43.2, 43.0, 14.8, 6.2, t['id_head_tr'], green_fc, green_ec, fs=8.9)
    module_box(43.2, 33.7, 14.8, 6.2, t['style_head_tr'], coral_fc, coral_ec, fs=8.7)

    feature_box(60.6, 43.0, 16.4, 6.2, t['id_feat_tr'], ec=green_ec, fs=8.3)
    feature_box(60.6, 33.7, 16.4, 6.2, t['style_feat_tr'], ec=coral_ec, fs=8.3)

    # Arrows inside Panel (a)
    arrow((17.7, 42.3), (22.1, 42.3))

    # Orthogonal split from CLIP-LoRA to ID Head & Style Head
    sx = 41.5
    ax.plot([40.1, sx], [42.0, 42.0], color='#334155', lw=1.35, zorder=5)
    ax.plot([sx, sx], [36.8, 46.1], color='#334155', lw=1.35, zorder=5)
    arrow((sx, 46.1), (43.1, 46.1))
    arrow((sx, 36.8), (43.1, 36.8))

    arrow((58.1, 46.1), (60.5, 46.1))
    arrow((58.1, 36.8), (60.5, 36.8))

    # Supervision / Loss arrows & equations
    arrow((77.1, 46.1), (79.9, 46.1), color=loss_green, lw=1.45)
    ax.text(80.3, 46.1, t['loss_id'], color='#135c3c', fontsize=8.8,
            va='center', ha='left', zorder=5)

    arrow((77.1, 36.8), (79.9, 36.8), color=loss_green, lw=1.45)
    ax.text(80.3, 36.8, t['loss_style'], color='#135c3c', fontsize=8.8,
            va='center', ha='left', zorder=5)

    # Two-headed orthogonality arrow between z_i and z_s
    arrow((68.8, 40.0), (68.8, 42.9), color=loss_green, lw=1.45, style='<|-|>')
    ax.text(69.8, 41.45, t['loss_ortho'], color='#135c3c', fontsize=8.6,
            va='center', ha='left', zorder=5)

    # Trained weights -> Weight Averaging (S6 & A100 Soup)
    arrow((92.4, 42.0), (98.9, 42.0), color='#a87a12', lw=1.5, ls='--')
    ax.text(95.6, 43.2, t['trained_w'], color='#8c650d', fontsize=8.3,
            style='italic', ha='center', va='bottom', linespacing=1.15, zorder=5)

    module_box(99.1, 37.9, 20.1, 8.2, t['soup'], gold_fc, gold_ec, lw=1.35, fs=9.0)

    # ── Panel (b): Dual-Branch Inference (strictly 1 module per block) ───────
    panel(0.8, 25.8, t['panel_b'])

    feature_box(2.4, 8.0, 12.8, 8.4, t['input'], ec='#475569', fs=8.9)

    # Top branch: CLIP-LoRA -> ID Head -> ID Feature v(x)
    module_box(18.6, 13.6, 18.0, 7.2, t['backbone_inf'], blue_fc, blue_ec, fs=8.8)
    module_box(39.4, 13.6, 15.2, 7.2, t['id_head_inf'], green_fc, green_ec, fs=8.8)
    feature_box(57.4, 13.6, 17.6, 7.2, t['id_feat_inf'], ec=green_ec, fs=8.3)

    # Bottom branch: Frozen StyleID Encoder -> StyleID Feature u(x)
    module_box(18.6, 3.6, 36.0, 7.2, t['styleid_enc'], blue_fc, blue_ec, fs=9.0)
    feature_box(57.4, 3.6, 17.6, 7.2, t['styleid_feat'], ec=blue_ec, fs=8.3)

    # Fusion module & final fused feature
    module_box(80.6, 8.0, 19.2, 8.4, t['fusion'], purple_fc, purple_ec, lw=1.35, fs=9.0)
    feature_box(102.6, 8.0, 16.6, 8.4, t['fused_feat'], ec=purple_ec, lw=1.3, fs=8.7)

    # Orthogonal split from Input Portrait to both branches
    ix = 16.8
    ax.plot([15.3, ix], [12.2, 12.2], color='#334155', lw=1.35, zorder=5)
    ax.plot([ix, ix], [7.2, 17.2], color='#334155', lw=1.35, zorder=5)
    arrow((ix, 17.2), (18.5, 17.2))
    arrow((ix, 7.2), (18.5, 7.2))

    # Branch internal arrows
    arrow((36.7, 17.2), (39.3, 17.2))
    arrow((54.7, 17.2), (57.3, 17.2))
    arrow((54.7, 7.2), (57.3, 7.2))

    # Orthogonal merge from both feature boxes to Equal-Weight Fusion
    mx = 77.8
    ax.plot([75.1, mx], [17.2, 17.2], color='#334155', lw=1.35, zorder=5)
    ax.plot([75.1, mx], [7.2, 7.2], color='#334155', lw=1.35, zorder=5)
    ax.plot([mx, mx], [7.2, 17.2], color='#334155', lw=1.35, zorder=5)
    arrow((mx, 12.2), (80.5, 12.2))

    # Fusion -> Fused Feature
    arrow((99.9, 12.2), (102.5, 12.2))

    # ── Dashed golden transfer connector: Weight Averaging -> Backbone + ID Head ─
    mid_y = 28.6
    soup_x = 109.15
    bb_x = 27.6
    hd_x = 47.0
    ax.plot([soup_x, soup_x, bb_x], [37.8, mid_y, mid_y],
            color='#a87a12', ls='--', lw=1.55, solid_capstyle='butt', zorder=5)
    for target_x in (bb_x, hd_x):
        arrow((target_x, mid_y), (target_x, 20.9), color='#a87a12', lw=1.55, ls='--')
    ax.text((hd_x + soup_x) / 2, mid_y, t['load'], color='#8c650d',
            fontsize=8.6, style='italic', ha='center', va='center',
            bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 2.0}, zorder=6)

    fig.subplots_adjust(left=0.004, right=0.996, bottom=0.01, top=0.99)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = 'fig1_architecture_vi' if vi else 'fig1_architecture'
    fig.savefig(out_dir / f'{stem}.pdf', bbox_inches='tight', pad_inches=0.06)
    fig.savefig(out_dir / f'{stem}.png', bbox_inches='tight', pad_inches=0.06, dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description='Generate Figure 1 (modular architecture).')
    parser.add_argument('--out-dir', type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    build_architecture(args.out_dir, 'en')
    build_architecture(args.out_dir, 'vi')
    print(f'Saved fig1_architecture(.pdf/.png) and fig1_architecture_vi(.pdf/.png) to {args.out_dir}')


if __name__ == '__main__':
    main()
