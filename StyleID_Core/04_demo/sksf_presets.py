"""Serve the four illustrative SKSF-A cross-style pairs from Figure 5 of the paper."""
import os
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from threading import Lock
import zipfile

import gdown

from checkpoints import CORE_DIR, file_sha256, verify


SKSF_DRIVE_ID = '1E0QBScC_0cXoMNn7JE1P4f6I9qMFagvz'
PRESET_DIR = CORE_DIR / 'data' / 'sksf-demo'

# Exact Figure 5 verification pairs at shared cosine threshold t = 0.30.
SKSF_PRESETS = {
    'sksf-0863': (
        'Cùng người · ID 124 (Style 3) · Lỗi StyleID được Dual-Branch sửa đúng',
        True,
        ('Photo/124.png', 'style3/124.PNG'),
    ),
    'sksf-0027': (
        'Cùng người · ID 4 (Style 7) · Lỗi StyleID được Dual-Branch sửa đúng',
        True,
        ('Photo/4.png', 'style7/4.PNG'),
    ),
    'sksf-0806': (
        'Cùng người · ID 116 (Style 2) · Lỗi StyleID được Dual-Branch sửa đúng',
        True,
        ('Photo/116.png', 'style2/116.png'),
    ),
    'sksf-1599': (
        'Khác người · ID 95 vs. 127 (Style 4) · Dual-Branch từ chối rõ hơn',
        False,
        ('Photo/95.png', 'style4/127.PNG'),
    ),
}

SKSF_IMAGE_SHA256 = {
    'Photo/124.png': '2c2230a9a6649e3745a68d0db150131c9e87b4f065ef3de8d820c4c9b9b6bf53',
    'style3/124.PNG': 'a5948fd029ceaf29f25f2f79aec3742954813c662a42577aa836aacf0d7da022',
    'Photo/4.png': '298fbe0000cfb972dfe964b47b71f94b66f28342d29ab14cbfb9e79407502efd',
    'style7/4.PNG': '6d2006363eb82f2e37f8808b860e2bacfe9dfc76c397cdf115895d9d5286c3a8',
    'Photo/116.png': '7b782cf3863efc4e40e4c6682bb76d61e3a764349acd2817b3e86d0bf7ef39da',
    'style2/116.png': '4ef85d45ef004902ab76e6aab55b8e7c7eaa9cd29c674c8d263d29fc47e00e2d',
    'Photo/95.png': '86f98fa8ddfe4b810ee357f59262db9858fcd7f1c30c083b71fbb9ebb06f0988',
    'style4/127.PNG': 'e06f1d57b390c17cf5ecef405ee405d5377b6f498bbafa77d2e3b372102435d9',
}

SKSF_PRESET_IMAGES = set(SKSF_IMAGE_SHA256)
SKSF_LOCK = Lock()


def _extract_sksf_presets(archive_path: Path, output: Path) -> None:
    remaining = SKSF_PRESET_IMAGES.copy()
    with zipfile.ZipFile(archive_path) as archive:
        for info in archive.infolist():
            if info.is_dir():
                continue
            parts = Path(info.filename).parts
            if len(parts) < 2:
                continue
            key = '/'.join(parts[-2:])
            if key not in remaining:
                continue
            target = output / key
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as source, target.open('wb') as destination:
                copyfileobj(source, destination)
            verify(target, SKSF_IMAGE_SHA256[key])
            remaining.remove(key)
            if not remaining:
                return
    raise FileNotFoundError(f'Archive SKSF-A thiếu ảnh: {", ".join(sorted(remaining))}')


def sksf_preset_paths(preset_id: str):
    _, _, names = SKSF_PRESETS[preset_id]
    with SKSF_LOCK:
        # 1. Cached demo folder or locally extracted SKSF-A_data directory
        configured_dir = os.environ.get('STYLEID_SKSF_DIR')
        search_dirs = [PRESET_DIR]
        if configured_dir:
            search_dirs.append(Path(configured_dir).expanduser())
        search_dirs.extend([CORE_DIR / 'data' / 'SKSF-A_data', CORE_DIR.parent / 'SKSF-A_data'])
        for root in search_dirs:
            paths = tuple(root / name for name in names)
            if all(path.is_file() and file_sha256(path) == SKSF_IMAGE_SHA256[name]
                   for path, name in zip(paths, names)):
                return paths

        # 2. Local archive or on-demand Drive download
        PRESET_DIR.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=PRESET_DIR) as temporary:
            staging = Path(temporary)
            configured_archive = os.environ.get('STYLEID_SKSF_ARCHIVE')
            local_archives = [
                Path(configured_archive).expanduser() if configured_archive else None,
                CORE_DIR / 'data' / 'SKSF-A.zip',
                CORE_DIR.parent / 'SKSF-A.zip',
            ]
            archive = next((p for p in local_archives if p is not None and p.is_file()), None)
            if archive is None:
                archive = staging / 'SKSF-A.zip'
                file_id = os.environ.get('STYLEID_SKSF_DRIVE_ID', SKSF_DRIVE_ID)
                result = gdown.download(id=file_id, output=str(archive), quiet=False, timeout=(10, 60))
                if result is None or not archive.is_file():
                    raise RuntimeError(f'Không tải được SKSF-A.zip từ Drive (ID {file_id})')
            _extract_sksf_presets(archive, staging)
            for name in SKSF_PRESET_IMAGES:
                target = PRESET_DIR / name
                target.parent.mkdir(parents=True, exist_ok=True)
                (staging / name).replace(target)
        return tuple(PRESET_DIR / name for name in names)
