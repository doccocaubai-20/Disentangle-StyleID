"""Generate Figure 2 (EN and VI): SKSF-A dataset examples (1 photo + 7 sketch styles).

Standalone reproducible script. Each source image is displayed as-is with its
original aspect ratio; IDs are the first two numerical stems common to all eight
folders (no recognition scores guide selection).

Run from any directory:
    python scripts/figures/make_fig2_dataset_examples.py [--images-dir PATH] [--out-dir PATH]
"""
import argparse
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_IMAGES = REPO_ROOT / 'SKSF-A_data'
DEFAULT_OUT = REPO_ROOT / 'output' / 'figures'


def main() -> None:
    parser = argparse.ArgumentParser(description='Generate Figure 2 (SKSF-A dataset examples).')
    parser.add_argument('--images-dir', type=Path, default=DEFAULT_IMAGES,
                        help='Directory containing SKSF-A Photo/ and style1..style7/ folders')
    parser.add_argument('--out-dir', type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    data = args.images_dir

    folders = ['Photo'] + [f'style{i}' for i in range(1, 8)]
    maps = {
        name: {p.stem: p for p in (data / name).iterdir() if p.suffix.lower() in ['.png', '.jpg', '.jpeg']}
        for name in folders
    }
    common = set.intersection(*(set(d) for d in maps.values()))
    ids = sorted(common, key=int)[:2]
    assert len(ids) == 2

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42})
    fig, axes = plt.subplots(2, 8, figsize=(15, 4.6), layout='constrained')
    manifest = []
    for row, identity in enumerate(ids):
        for col, folder in enumerate(folders):
            ax = axes[row, col]
            p = maps[folder][identity]
            with Image.open(p) as im:
                ax.imshow(im.convert('RGB'))
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if row == 0:
                ax.set_title('Ảnh chụp' if col == 0 else f'Phong cách {col}', fontsize=10, pad=8)
            if col == 0:
                ax.set_ylabel(f'Danh tính {identity}', fontsize=10)
            rel = str(p.relative_to(data)).replace('\\', '/')
            manifest.append({
                'identity': identity,
                'group': folder,
                'source': rel,
                'sha256': hashlib.sha256(p.read_bytes()).hexdigest(),
            })
    fig.savefig(out_dir / 'fig2_dataset_examples_vi.png', dpi=200, bbox_inches='tight', pad_inches=0.08)
    fig.savefig(out_dir / 'fig2_dataset_examples_vi.pdf', bbox_inches='tight', pad_inches=0.08)

    for row, identity in enumerate(ids):
        for col in range(8):
            if row == 0:
                axes[row, col].set_title('Photo' if col == 0 else f'Style {col}', fontsize=10, pad=8)
            if col == 0:
                axes[row, col].set_ylabel(f'Identity {identity}', fontsize=10)
    fig.savefig(out_dir / 'fig2_dataset_examples.png', dpi=200, bbox_inches='tight', pad_inches=0.08)
    fig.savefig(out_dir / 'fig2_dataset_examples.pdf', bbox_inches='tight', pad_inches=0.08)
    plt.close(fig)

    (out_dir / 'fig2_dataset_examples_manifest.json').write_text(
        json.dumps({
            'purpose': 'Illustrate existing SKSF-A data, not generated or retrieved results',
            'selection': 'First two numerical identity stems present in all eight folders',
            'image_handling': 'Original images displayed without retouching, same aspect ratio',
            'dataset_source': 'https://github.com/kwanyun/SKSF-A/',
            'citation': 'Yun et al., Stylized Face Sketch Extraction via Generative Prior with Limited Data, CGF 2024, doi:10.1111/cgf.15045',
            'images': manifest,
        }, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(f'Saved fig2_dataset_examples(.pdf/.png) and _vi to {out_dir} for IDs: {",".join(ids)}')


if __name__ == '__main__':
    main()
