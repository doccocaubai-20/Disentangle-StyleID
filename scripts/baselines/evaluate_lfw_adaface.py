"""Evaluate AdaFace IR101 (WebFace12M) on locked LFW View 2 (6,000 pairs).

Reproduces the AdaFace IR101 row in Table 4 of the Disentangle-StyleID
manuscript on the exact 6,000 LFW View 2 pairs (7,701 unique images, 10 folds)
embedded in StyleID_Core/03_benchmark/colab/Kiem_Chung_Full_4Models_Colab.ipynb.

Default face selection (`--face-selection center`) selects the SCRFD-10G
detection whose bounding-box center is nearest to the image center (breaking
ties by area and confidence) and aligns 5 landmarks to 112x112, matching
Section 4.1.2 and Table 4 of the final manuscript (99.83% TPR@1%, 99.82%
Acc@0.3, 0.999294 AUROC).
"""
import argparse
import ast
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from importlib import metadata
import io
import json
from pathlib import Path
import sys
import tarfile
from threading import Event, Lock
import time
import zlib

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


REPO_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = 'StyleID_Core/03_benchmark/colab/Kiem_Chung_Full_4Models_Colab.ipynb'
ARCHIVE_SHA = 'b47c8422c8cded889dc5a13418c4bc2abbda121092b3533a83306f90d900100a'
ADAFACE_SHA = '2ea535a43877bd3de8091903935c783ce335be66a9f8917fae9a7a18ae4bbf56'
DETECTOR_SHA = '5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91'
ADAFACE_REVISION = '54f602a0737bd1ee4a4e7e9fd089a485f397fefd'

STYLEID = 'StyleID'
DUAL = 'Dual-Branch (Ours)'
ADA = 'AdaFace IR101 WebFace12M'
FUSION = 'StyleID + AdaFace 50/50'
STATE_LOCK = Lock()


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict]:
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    with Path(path).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value) -> None:
    with STATE_LOCK:
        target = Path(path)
        temporary = target.with_suffix(target.suffix + '.partial')
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        for attempt in range(40):
            try:
                temporary.replace(target)
                return
            except PermissionError:
                if attempt == 39:
                    raise
                time.sleep(0.05)


def read_json(path: Path):
    with STATE_LOCK:
        return json.loads(Path(path).read_text(encoding='utf-8'))


def protocol(repo: Path):
    notebook = json.loads((repo / NOTEBOOK).read_text(encoding='utf-8'))
    source, = (''.join(c['source']) for c in notebook['cells'] if 'LFW_URL =' in ''.join(c['source']))
    statements = [
        node for node in ast.parse(source).body
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Attribute)
        and node.value.func.attr == 'write_bytes'
    ]
    statement, = statements
    literal, = [
        node.value for node in ast.walk(statement)
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and len(node.value) > 500
    ]
    raw = zlib.decompress(base64.b64decode(literal))
    pairs = list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
    keys = sorted({row[column] for row in pairs for column in ('left', 'right')})
    if len(pairs) != 6000 or len(keys) != 7701:
        raise ValueError('Expected 6000 LFW pairs and 7701 distinct images')
    if Counter((int(p['fold']), int(p['label'])) for p in pairs) != {(f, y): 300 for f in range(10) for y in (0, 1)}:
        raise ValueError('Each LFW fold must contain 300 positive and 300 negative pairs')
    index = {key: i for i, key in enumerate(keys)}
    return (
        pairs,
        keys,
        np.array([index[p['left']] for p in pairs]),
        np.array([index[p['right']] for p in pairs]),
        hashlib.sha256(raw).hexdigest(),
    )


def evaluate(scores: np.ndarray, labels: np.ndarray, folds: np.ndarray):
    fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
    metrics = {
        'TPR@1% FPR': float(tpr[fpr <= 0.01].max()),
        **{f'Acc@{t:g}': float(np.mean((scores >= t) == labels)) for t in (0.3, 0.4, 0.5)},
        'AUROC': float(roc_auc_score(labels, scores)),
    }
    grid = np.linspace(-0.2, 0.95, 200)
    correct = np.zeros(len(scores), dtype=bool)
    details = []
    for fold in range(10):
        train, test = folds != fold, folds == fold
        train_accuracy = np.mean((scores[train, None] >= grid[None, :]) == labels[train, None], axis=0)
        threshold = float(grid[np.argmax(train_accuracy)])
        correct[test] = (scores[test] >= threshold) == labels[test]
        details.append({
            'fold': fold,
            'threshold': threshold,
            'accuracy': float(correct[test].mean()),
            'correct': int(correct[test].sum()),
            'pairs': int(test.sum()),
        })
    accuracy = np.array([row['accuracy'] for row in details])
    metrics.update({
        '10-fold mean': float(accuracy.mean()),
        '10-fold std': float(accuracy.std()),
        '10-fold correct pairs': int(correct.sum()),
    })
    return metrics, details, correct


def reference_scores(cache: Path, pairs: list[dict]):
    references, hashes = {}, {}
    files = [
        (STYLEID, 'styleid_lfw_scores.csv'),
        ('ID + Style (no ortho.)', 'no_ortho_lfw_scores.csv'),
        ('Disentangle ID512', 'disentangle_lfw_scores.csv'),
    ]
    if not all((cache / fn).is_file() for _, fn in files):
        return {}, {}
    for name, filename in files:
        path = cache / filename
        rows = read_csv(path)
        if len(rows) != len(pairs):
            raise ValueError(f'Unexpected cached pair count for {name}')
        for key in ('left', 'right', 'label', 'fold'):
            if [r[key] for r in rows] != [r[key] for r in pairs]:
                raise ValueError(f'Cached {name} pair order differs at {key}')
        references[name] = np.array([float(row['score']) for row in rows])
        hashes[filename] = sha_file(path)
    references[DUAL] = 0.5 * (references[STYLEID] + references['Disentangle ID512'])
    return references, hashes


def prepare_images(archive_path: Path, work: Path, keys: list[str]):
    if sha_file(archive_path) != ARCHIVE_SHA:
        raise ValueError('LFW funneled archive SHA-256 differs from the pinned input')
    directory = work / 'images'
    remaining = set(keys)
    hashes = {}
    with tarfile.open(archive_path, 'r|gz') as archive:
        for member in archive:
            key = '/'.join(member.name.split('/')[-2:])
            if not member.isfile() or key not in remaining:
                continue
            if Path(key).is_absolute() or '..' in Path(key).parts:
                raise ValueError('Invalid archive member')
            with archive.extractfile(member) as stream:
                raw = stream.read()
            hashes[key] = hashlib.sha256(raw).hexdigest()
            target = directory / key
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.is_file() or sha_file(target) != hashes[key]:
                target.write_bytes(raw)
            remaining.remove(key)
    if remaining:
        raise ValueError(f'Archive is missing {len(remaining)} images')
    print('Verified and staged all 7,701 images from the pinned LFW funneled archive', flush=True)
    return directory, hashes


def align_images(directory: Path, keys: list[str], hashes: dict, work: Path, output: Path,
                 detector_path: Path, threads: int, face_selection: str = 'center'):
    import cv2
    from insightface.model_zoo.model_zoo import ModelRouter
    from insightface.utils.face_align import norm_crop
    import onnxruntime as ort
    from PIL import Image

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    detector = ModelRouter(str(detector_path)).get_model(providers=['CPUExecutionProvider'], sess_options=options)
    detector.prepare(ctx_id=-1, input_size=(640, 640), det_thresh=0.5)
    crop_path = work / 'crops_bgr.npy'
    progress_path = work / 'alignment_progress.json'
    mode = 'r+' if crop_path.exists() and progress_path.exists() else 'w+'
    crops = np.lib.format.open_memmap(crop_path, mode=mode, dtype='uint8', shape=(len(keys), 112, 112, 3))
    records = read_json(progress_path) if mode == 'r+' else []
    if [(r['key'], r['image_sha256']) for r in records] != [(key, hashes[key]) for key in keys[:len(records)]]:
        raise ValueError('Saved alignment progress does not match the locked image order')
    started = time.monotonic()
    for i in range(len(records), len(keys)):
        key = keys[i]
        with Image.open(directory / key) as image:
            if image.size != (250, 250):
                raise ValueError(f'Expected native 250x250 LFW image: {key}')
            bgr = np.ascontiguousarray(np.asarray(image.convert('RGB'))[:, :, ::-1])
        boxes, landmarks = detector.detect(bgr)
        resolution = 640
        if len(boxes) == 0:
            resolution = 128
            boxes, landmarks = detector.detect(bgr, input_size=(128, 128))
        chosen = None
        if landmarks is not None:
            valid = [idx for idx, points in enumerate(landmarks) if np.isfinite(points).all()]
            if valid:
                areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
                if face_selection == 'center':
                    centers = (boxes[:, :2] + boxes[:, 2:4]) * 0.5
                    distances = ((centers - np.array([bgr.shape[1], bgr.shape[0]]) * 0.5) ** 2).sum(axis=1)
                    chosen = min(valid, key=lambda j: (distances[j], -areas[j], -boxes[j, 4]))
                else:
                    chosen = max(valid, key=lambda j: (areas[j], boxes[j, 4]))
        record = {
            'key': key,
            'image_sha256': hashes[key],
            'detected_faces': len(boxes),
            'preprocessing': 'aligned' if chosen is not None else 'center_square',
            'detector_size': resolution if chosen is not None else None,
            'confidence': float(boxes[chosen, 4]) if chosen is not None else None,
            'landmarks': landmarks[chosen].tolist() if chosen is not None else None,
        }
        crops[i] = (
            norm_crop(bgr, landmark=landmarks[chosen], image_size=112)
            if chosen is not None
            else cv2.resize(bgr, (112, 112), interpolation=cv2.INTER_AREA)
        )
        records.append(record)
        if len(records) % 250 == 0 or len(records) == len(keys):
            crops.flush()
            write_json(progress_path, records)
            print(f'Alignment {len(records)}/{len(keys)}, {time.monotonic() - started:.0f}s', flush=True)
    write_json(output / 'image_audit.json', records)
    write_csv(
        output / 'detector_coverage.csv',
        [{key: value for key, value in record.items() if key != 'landmarks'} for record in records],
    )
    return crops, records


def encode(model_dir: Path, work: Path, threads: int, cancel: Event) -> np.ndarray:
    import torch
    from safetensors.torch import load_file

    alignment_progress = work / 'alignment_progress.json'
    while not alignment_progress.exists():
        if cancel.wait(1):
            raise RuntimeError('Alignment stopped before preparing AdaFace inputs')
    crops = np.load(work / 'crops_bgr.npy', mmap_mode='r', allow_pickle=False)
    sys.path.insert(0, str((model_dir / 'adaface').resolve()))
    try:
        from models.iresnet.model import IR_101
    finally:
        sys.path.pop(0)
    torch.set_num_threads(threads)
    model = IR_101(input_size=(112, 112), output_dim=512).eval()
    state = load_file(str(model_dir / 'adaface/model.safetensors'))
    prefix = 'model.net.'
    if not all(k.startswith(prefix) for k in state):
        raise ValueError('Unexpected AdaFace state dictionary')
    model.load_state_dict({k.removeprefix(prefix): value for k, value in state.items()}, strict=True)
    progress_path = work / 'embedding_progress.npz'
    vectors = np.zeros((len(crops), 512), dtype=np.float64)
    done = 0
    if progress_path.exists():
        with np.load(progress_path, allow_pickle=False) as saved:
            done = int(saved['done'])
            vectors[:] = saved['vectors']
        if not 0 <= done <= len(crops) or not np.allclose(np.linalg.norm(vectors[:done], axis=1), 1, atol=1e-5):
            raise ValueError('Invalid saved AdaFace embeddings')
    started = time.monotonic()
    with torch.inference_mode():
        for start in range(done, len(crops), 16):
            required = min(start + 16, len(crops))
            while len(read_json(alignment_progress)) < required:
                if cancel.wait(1):
                    raise RuntimeError('Alignment stopped before completing AdaFace inputs')
            images = crops[start:start + 16]
            rgb = np.ascontiguousarray(images[:, :, :, ::-1].transpose(0, 3, 1, 2))
            x = torch.from_numpy(rgb).float().div_(127.5).sub_(1)
            embedding = model(x).numpy().astype(np.float64)
            norm = np.linalg.norm(embedding, axis=1, keepdims=True)
            if not np.isfinite(embedding).all() or not (norm > 0).all():
                raise ValueError('Invalid AdaFace output')
            done = start + len(images)
            vectors[start:done] = embedding / norm
            if done % 256 == 0 or done == len(crops):
                partial = work / 'embedding_progress.partial.npz'
                np.savez_compressed(partial, vectors=vectors, done=done)
                partial.replace(progress_path)
                print(f'AdaFace {done}/{len(crops)}, {time.monotonic() - started:.0f}s', flush=True)
    return vectors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=REPO_ROOT, help='Repository root path')
    parser.add_argument('--models', type=Path, required=True,
                        help='Directory with scrfd_10g_bnkps.onnx and adaface/model.safetensors')
    parser.add_argument('--archive', type=Path, required=True, help='Path to lfw-funneled.tgz')
    parser.add_argument('--work', type=Path, required=True, help='Working directory for staged images and progress')
    parser.add_argument('--output', type=Path, required=True, help='Output directory for metrics and scores')
    parser.add_argument('--reference-cache', type=Path,
                        help='Optional directory with cached internal LFW score CSVs (e.g. kiem_chung_data)')
    parser.add_argument('--face-selection', choices=('center', 'largest'), default='center',
                        help='Multi-face selection policy (default: center, matching Table 4 of the paper)')
    parser.add_argument('--threads', type=int, default=6)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    args.work.mkdir(parents=True, exist_ok=True)
    pairs, keys, left, right, pair_sha = protocol(args.repo)
    labels = np.array([int(row['label']) for row in pairs])
    folds = np.array([int(row['fold']) for row in pairs])

    ref_cache = args.reference_cache or (args.repo / 'kiem_chung_data')
    references, reference_hashes = reference_scores(ref_cache, pairs) if ref_cache.is_dir() else ({}, {})

    weights = args.models / 'adaface/model.safetensors'
    detector = args.models / 'scrfd_10g_bnkps.onnx'
    if sha_file(weights) != ADAFACE_SHA or sha_file(detector) != DETECTOR_SHA:
        raise ValueError('AdaFace or SCRFD checkpoint SHA-256 differs from the pinned release')

    detector_desc = (
        'SCRFD 10G 640x640, then 128x128 on misses, threshold 0.5; '
        + ('select bbox center nearest the image center, then largest area and confidence'
           if args.face_selection == 'center' else 'largest area then confidence')
    )
    versions = {}
    for pkg in ('torch', 'onnxruntime', 'insightface', 'numpy', 'scikit-learn', 'Pillow'):
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = None

    plan = {
        'pairs_sha256': pair_sha,
        'notebook_sha256': sha_file(args.repo / NOTEBOOK),
        'reference_score_sha256': reference_hashes,
        'archive_sha256': ARCHIVE_SHA,
        'adaface_sha256': ADAFACE_SHA,
        'adaface_revision': ADAFACE_REVISION,
        'detector_sha256': DETECTOR_SHA,
        'pairs': len(pairs),
        'unique_images': len(keys),
        'detector': detector_desc,
        'alignment': 'Five-landmark ArcFace 112x112; center-square INTER_AREA 112x112 fallback',
        'input': 'LFW funneled native 250x250 RGB; AdaFace aligned 112x112 normalized to [-1,1]',
        'views': 'Single image without horizontal-flip fusion',
        'cv': 'Official 10 folds; optimize accuracy on 9 folds over 200 thresholds linspace(-0.2,0.95); first tie',
        'pooled_tpr': 'Maximum empirical ROC TPR with pooled FPR <= 0.01',
        'versions': versions,
    }
    lock = args.work / 'plan.json'
    if lock.exists() and json.loads(lock.read_text(encoding='utf-8')) != plan:
        raise ValueError('Saved work belongs to a different protocol')
    write_json(lock, plan)
    write_json(args.output / 'plan.json', plan)

    directory, hashes = prepare_images(args.archive, args.work, keys)
    cancel = Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        inference = pool.submit(encode, args.models, args.work, args.threads, cancel)
        try:
            _, image_audit = align_images(
                directory, keys, hashes, args.work, args.output, detector, args.threads, args.face_selection
            )
            vectors = inference.result()
        finally:
            cancel.set()

    references[ADA] = (vectors[left] * vectors[right]).sum(axis=1)
    if STYLEID in references:
        references[FUSION] = (references[STYLEID] + references[ADA]) * 0.5

    metric_rows, fold_rows, correct_columns = [], [], {}
    for name, score in references.items():
        measured, details, correct = evaluate(score, labels, folds)
        metric_rows.append({'model': name, **measured})
        fold_rows.extend({'model': name, **row} for row in details)
        correct_columns[name] = correct

    write_csv(args.output / 'metrics.csv', metric_rows)
    write_csv(args.output / 'fold_metrics.csv', fold_rows)
    write_csv(args.output / 'verification_scores.csv', [
        {
            **{k: row[k] for k in ('left', 'right', 'label', 'fold')},
            'pair_id': row.get('pair_id', f'lfw-{i:04d}'),
            **{name: values[i] for name, values in references.items()},
        }
        for i, row in enumerate(pairs)
    ])
    write_csv(args.output / 'fold_predictions.csv', [
        {
            'pair_id': row.get('pair_id', f'lfw-{i:04d}'),
            'fold': row['fold'],
            **{name: int(values[i]) for name, values in correct_columns.items()},
        }
        for i, row in enumerate(pairs)
    ])
    results = {
        'status': 'complete',
        'metrics': metric_rows,
        'protocol': plan,
        'script_sha256': sha_file(Path(__file__)),
        'coverage': dict(Counter(row['preprocessing'] for row in image_audit)),
        'aligned_crops_sha256': sha_file(args.work / 'crops_bgr.npy'),
        'image_manifest_sha256': sha_file(args.output / 'image_audit.json'),
    }
    write_json(args.output / 'results.json', results)
    print(json.dumps(results['metrics'], ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
