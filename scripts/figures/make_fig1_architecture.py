"""Generate Figure 1 (EN and VI): Disentangle-StyleID training and dual-branch inference.

Modular block diagram where each block represents a single architectural or
supervision module, following the revised Neurocomputing manuscript layout.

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
    fig, ax = plt.subplots(figsize=(12.2, 6.2))
    ax.set(xlim=(0, 120), ylim=(0, 62))
    ax.axis('off')

    t = {
        'panel_a': (
            '(a) Huấn luyện nhánh danh tính (Disentangle ID512)'
            if vi else '(a) Training the identity branch (Disentangle ID512)'
        ),
        'data': (
            'StyleBench-S\nNhãn danh tính\n& phong cách'
            if vi else 'StyleBench-S\nIdentity &\nstyle labels'
        ),
        'backbone_tr': (
            'CLIP ViT-L/14 + LoRA\n(r=8, α=1)\nĐặc trưng 768D'
            if vi else 'CLIP ViT-L/14 + LoRA\n(r=8, α=1)\n768D features'
        ),
        'id_head_tr': (
            'Đầu danh tính (ID Head)\nLinear–BN–PReLU\n→ Chuẩn hóa L2 (512D)'
            if vi else 'Identity Head\nLinear–BN–PReLU\n→ L2 Norm (512D)'
        ),
        'style_head_tr': (
            'Đầu phong cách\nLinear–BN–PReLU\n→ Chuẩn hóa L2 (256D)'
            if vi else 'Style Head\nLinear–BN–PReLU\n→ L2 Norm (256D)'
        ),
        'id_loss': (
            'Hàm mất mát danh tính\n' + r'$\mathcal{L}_{\mathrm{angular}} + \mathcal{L}_{\mathrm{supcon}}$'
            if vi else 'Identity Losses\n' + r'$\mathcal{L}_{\mathrm{angular}} + \mathcal{L}_{\mathrm{supcon}}$'
        ),
        'ortho_loss': (
            'Phạt trực giao chiếu\n' + r'$P: 512\!\to\!256,\; 0.1\,\mathcal{L}_{\mathrm{ortho}}$'
            if vi else 'Orthogonality Regularizer\n' + r'$P: 512\!\to\!256,\; 0.1\,\mathcal{L}_{\mathrm{ortho}}$'
        ),
        'style_loss': (
            'Bộ phân loại phong cách\n' + r'$0.5\,\mathcal{L}_{\mathrm{style}}$'
            if vi else 'Style Classifier\n' + r'$0.5\,\mathcal{L}_{\mathrm{style}}$'
        ),
        'soup': (
            'Trung bình trọng số\n(S6 & A100 Soup)\n' + r'$\theta_{\mathrm{ID}} = \frac{1}{2}(\theta_{\mathrm{S6}} + \theta_{\mathrm{A100}})$'
            if vi else 'Checkpoint Averaging\n(S6 & A100 Soup)\n' + r'$\theta_{\mathrm{ID}} = \frac{1}{2}(\theta_{\mathrm{S6}} + \theta_{\mathrm{A100}})$'
        ),
        'load': (
            'Nạp trọng số backbone & đầu danh tính đã trung bình (bỏ đầu phong cách)'
            if vi else 'Load averaged backbone & ID head weights (discard style head)'
        ),
        'panel_b': '(b) Suy luận hai nhánh' if vi else '(b) Dual-branch inference',
        'input': 'Chân dung\nđầu vào\n' + r'$x$' if vi else 'Input\nPortrait\n' + r'$x$',
        'backbone_inf': (
            'CLIP ViT-L/14 + LoRA\nTrọng số trung bình (cố định)'
            if vi else 'CLIP ViT-L/14 + LoRA\nAveraged weights (frozen)'
        ),
        'id_head_inf': (
            'Đầu danh tính (ID Head)\nLinear–BN–PReLU (512D)'
            if vi else 'Identity Head\nLinear–BN–PReLU (512D)'
        ),
        'styleid_enc': (
            'Bộ mã hóa StyleID gốc (Yun và cộng sự)\nChiếu đặc trưng cố định (không huấn luyện lại)'
            if vi else 'Official StyleID Encoder (Yun et al.)\nFrozen visual projection (no retraining)'
        ),
        'norm_512': 'Chuẩn hóa L2\n' + r'$v(x) \in \mathbb{R}^{512}$' if vi else 'L2 Normalize\n' + r'$v(x) \in \mathbb{R}^{512}$',
        'norm_768': 'Chuẩn hóa L2\n' + r'$u(x) \in \mathbb{R}^{768}$' if vi else 'L2 Normalize\n' + r'$u(x) \in \mathbb{R}^{768}$',
        'fusion': (
            'Kết hợp đều trọng số\n' + r'$d_{0.5}(x) = [\sqrt{0.5}\,u;\,\sqrt{0.5}\,v]$' + '\nVector 1280D'
            if vi else 'Equal-Weight Fusion\n' + r'$d_{0.5}(x) = [\sqrt{0.5}\,u;\,\sqrt{0.5}\,v]$' + '\n1280D embedding'
        ),
    }

    def panel(y: float, height: float, title: str) -> None:
        ax.add_patch(FancyBboxPatch(
            (0.8, y), 118.4, height, boxstyle='round,pad=0.2,rounding_size=1.3',
            facecolor='#fbfcfe', edgecolor='#cbd5e1', linewidth=1.0, zorder=1,
        ))
        ax.text(2.8, y + height - 2.0, title, fontsize=11.0, weight='bold',
                color='#0f172a', va='center', zorder=2)

    def node(x: float, y: float, w: float, h: float, label: str, fc: str,
             ec: str = '#475569', lw: float = 1.1, bold: bool = False, fs: float = 8.9) -> None:
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle='round,pad=0.12,rounding_size=0.9',
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2,
        ))
        ax.text(x + w / 2, y + h / 2, label, color='#0f172a',
                va='center', ha='center', fontsize=fs,
                weight='bold' if bold else 'normal', linespacing=1.32, zorder=3)

    def arrow(start: tuple[float, float], end: tuple[float, float],
              color: str = '#475569', lw: float = 1.3) -> None:
        ax.annotate('', xy=end, xytext=start, arrowprops={
            'arrowstyle': '-|>', 'color': color, 'lw': lw,
            'mutation_scale': 12, 'shrinkA': 1.5, 'shrinkB': 1.5,
        }, zorder=4)

    blue_fc = '#eaf1f8'
    green_fc = '#e6f3ec'
    teal_fc = '#e9f5f7'
    rose_fc = '#fceeed'
    amber_fc = '#fff4e5'
    slate_fc = '#f1f5f9'
    gold_fc = '#fdf5db'
    purple_fc = '#f0e7f8'
    gray_fc = '#f5f7fa'

    # ── Panel (a): Training the identity branch (one module per block) ──
    panel(33.2, 28.0, t['panel_a'])
    node(2.4, 40.5, 14.6, 11.4, t['data'], blue_fc, '#475569')
    node(19.6, 40.5, 21.0, 11.4, t['backbone_tr'], green_fc, '#2f6f4e')
    node(43.6, 48.6, 20.4, 8.2, t['id_head_tr'], green_fc, '#2f6f4e')
    node(43.6, 35.4, 20.4, 8.2, t['style_head_tr'], teal_fc, '#3b7485')

    node(67.6, 51.0, 23.2, 6.4, t['id_loss'], rose_fc, '#b25353', fs=8.6)
    node(67.6, 43.0, 23.2, 6.4, t['ortho_loss'], amber_fc, '#b06a14', fs=8.6)
    node(67.6, 35.0, 23.2, 6.4, t['style_loss'], slate_fc, '#64748b', fs=8.6)

    node(94.8, 40.2, 22.4, 12.0, t['soup'], gold_fc, '#a1740a', lw=1.3)

    # Panel (a) connectors
    arrow((17.1, 46.2), (19.5, 46.2))
    arrow((40.7, 48.6), (43.5, 52.2))
    arrow((40.7, 43.8), (43.5, 40.0))

    arrow((64.1, 54.2), (67.5, 54.2))
    arrow((64.1, 50.6), (67.5, 47.4))
    arrow((64.1, 41.6), (67.5, 45.0))
    arrow((64.1, 38.2), (67.5, 38.2))

    # Collector bracket from training objectives to checkpoint averaging
    bx = 92.4
    ax.plot([90.9, bx, bx, 90.9], [54.2, 54.2, 38.2, 38.2], color='#64748b', lw=1.1, zorder=3)
    ax.plot([90.9, bx], [46.2, 46.2], color='#64748b', lw=1.1, zorder=3)
    arrow((bx, 46.2), (94.7, 46.2))

    # ── Panel (b): Dual-branch inference (one module per block) ──
    panel(0.8, 27.0, t['panel_b'])
    node(2.4, 8.2, 13.0, 9.6, t['input'], gray_fc, '#64748b')

    # Top branch: Averaged CLIP-LoRA -> Identity Head -> L2 Normalize (512D)
    node(18.6, 14.8, 23.4, 8.2, t['backbone_inf'], green_fc, '#2f6f4e')
    node(45.2, 14.8, 21.8, 8.2, t['id_head_inf'], green_fc, '#2f6f4e')
    node(70.2, 14.8, 16.0, 8.2, t['norm_512'], green_fc, '#2f6f4e')

    # Bottom branch: Official StyleID Encoder -> L2 Normalize (768D)
    node(18.6, 3.2, 48.4, 8.2, t['styleid_enc'], blue_fc, '#3b6ea5')
    node(70.2, 3.2, 16.0, 8.2, t['norm_768'], blue_fc, '#3b6ea5')

    # Fusion module
    node(90.0, 7.2, 27.2, 11.6, t['fusion'], purple_fc, '#7e4ea3', lw=1.35, bold=True, fs=8.8)

    # Panel (b) connectors
    arrow((15.5, 14.8), (18.5, 18.6))
    arrow((15.5, 11.2), (18.5, 7.6))
    arrow((42.1, 18.9), (45.1, 18.9))
    arrow((67.1, 18.9), (70.1, 18.9))
    arrow((67.1, 7.3), (70.1, 7.3))
    arrow((86.3, 18.4), (89.9, 14.8))
    arrow((86.3, 7.8), (89.9, 11.2))

    # ── Dashed golden transfer connector from Soup to BOTH inference modules ──
    mid_y = 30.5
    soup_x = 106.0
    bb_x = 30.3
    hd_x = 56.1
    ax.plot([soup_x, soup_x, bb_x], [40.1, mid_y, mid_y],
            color='#a1740a', ls='--', lw=1.55, solid_capstyle='butt', zorder=4)
    for target_x in (bb_x, hd_x):
        ax.annotate('', xy=(target_x, 23.1), xytext=(target_x, mid_y), arrowprops={
            'arrowstyle': '-|>', 'color': '#a1740a', 'lw': 1.55, 'ls': '--',
            'mutation_scale': 13, 'shrinkA': 0, 'shrinkB': 1,
        }, zorder=4)
    ax.text((hd_x + soup_x) / 2 - 4.0, mid_y + 0.55, t['load'], color='#855c06',
            fontsize=8.6, style='italic', ha='center', va='bottom',
            bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 1.2}, zorder=5)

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
