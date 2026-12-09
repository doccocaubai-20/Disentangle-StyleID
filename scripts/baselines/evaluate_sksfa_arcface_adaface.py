"""Evaluate ArcFace AntelopeV2 and AdaFace IR101 (WebFace12M) on locked SKSF-A.

Reproduces the ArcFace AntelopeV2 and AdaFace IR101 WebFace12M rows in Tables 1
and 2 of the Disentangle-StyleID manuscript on the exact locked 1,876-pair
verification split and 134-gallery / 938-query retrieval split embedded in
StyleID_Core/03_benchmark/colab/Kiem_Chung_Full_4Models_Colab.ipynb.

Face alignment uses AntelopeV2 SCRFD-10G at 640x640, retrying misses at 128x128
(confidence threshold 0.5, largest area then confidence) with 5-landmark
alignment to 112x112, and a centered square INTER_AREA resize fallback when
detection fails.
"""
import argparse
import ast
import base64
from collections import Counter
import csv
import hashlib
from importlib import metadata
import io
import json
from pathlib import Path
import sys
import zipfile
import zlib

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


REPO_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = 'StyleID_Core/03_benchmark/colab/Kiem_Chung_Full_4Models_Colab.ipynb'
ANTELOPE_SHA = '8e182f14fc6e80b3bfa375b33eb6cff7ee05d8ef7633e738d1c89021dcf0c5c5'
ADAFACE_REVISION = '54f602a0737bd1ee4a4e7e9fd089a485f397fefd'
ADAFACE_SHA = '2ea535a43877bd3de8091903935c783ce335be66a9f8917fae9a7a18ae4bbf56'

STYLEID = 'StyleID'
SOUP = 'Disentangle ID512'
NO_ORTHO = 'ID + Style (no ortho.)'
DUAL = 'Dual-Branch (Ours)'
ARC = 'ArcFace AntelopeV2'
ADA = 'AdaFace IR101 WebFace12M'
FUSION = 'StyleID + AdaFace 50/50'


def sha_file(path: Path) -> str:
    with path.open('rb') as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
        return digest.hexdigest()


def load_protocol(repo: Path):
    notebook = json.loads((repo / NOTEBOOK).read_text(encoding='utf-8'))
    source, = (
        ''.join(cell['source'])
        for cell in notebook['cells']
        if 'b64_pairs =' in ''.join(cell['source'])
    )
    assignments = {
        target.id: node.value
        for node in ast.parse(source).body
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    pair_bytes = zlib.decompress(base64.b64decode(ast.literal_eval(assignments['b64_pairs'])))
    hash_literal, = (
        node.value
        for node in ast.walk(assignments['sksf_hashes'])
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    )
    hashes = json.loads(zlib.decompress(base64.b64decode(hash_literal)))
    keys = sorted(hashes)
    key_index = {key: i for i, key in enumerate(keys)}
    pairs = list(csv.DictReader(io.StringIO(pair_bytes.decode('utf-8-sig'))))
    labels = np.array([int(row['label']) for row in pairs])
    left = np.array([key_index[row['left']] for row in pairs])
    right = np.array([key_index[row['right']] for row in pairs])
    gallery = np.array([i for i, key in enumerate(keys) if key.startswith('Photo/')])
    queries = np.array([i for i, key in enumerate(keys) if not key.startswith('Photo/')])
    id_to_gallery = {Path(keys[i]).stem: j for j, i in enumerate(gallery)}
    truth = np.array([id_to_gallery[Path(keys[i]).stem] for i in queries])
    if (len(keys), len(gallery), len(queries), len(pairs)) != (1072, 134, 938, 1876):
        raise ValueError('Unexpected SKSF-A protocol size')
    if Counter(labels) != {0: 938, 1: 938}:
        raise ValueError('Unexpected verification label counts')
    return (
        keys,
        hashes,
        pairs,
        (labels, left, right),
        (gallery, queries, truth),
        hashlib.sha256(pair_bytes).hexdigest(),
    )


def load_reference(cache: Path, keys: list[str]):
    reference = {}
    for name, filename, dimensions in (
        (STYLEID, 'styleid_sksf_vectors.npz', 768),
        (NO_ORTHO, 'no_ortho_sksf_vectors.npz', 512),
        (SOUP, 'disentangle_sksf_vectors.npz', 512),
    ):
        path = cache / filename
        if not path.is_file():
            return {}
        with np.load(path, allow_pickle=False) as artifact:
            if artifact['keys'].tolist() != keys or artifact['vectors'].shape != (len(keys), dimensions):
                raise ValueError(f'Unexpected cached embedding order or shape for {name}')
            vectors = artifact['vectors'].astype(np.float64)
        if not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5):
            raise ValueError(f'Invalid reference embeddings for {name}')
        reference[name] = vectors
    return reference


def ort_options(threads: int):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    return {'providers': ['CPUExecutionProvider'], 'sess_options': options}


def extract_antelope(model_dir: Path) -> None:
    if (model_dir / 'scrfd_10g_bnkps.onnx').is_file() and (model_dir / 'glintr100.onnx').is_file():
        return
    archive = model_dir / 'antelopev2.zip'
    if sha_file(archive) != ANTELOPE_SHA:
        raise ValueError('AntelopeV2 release SHA-256 differs from the pinned digest')
    with zipfile.ZipFile(archive) as release:
        for name in ('scrfd_10g_bnkps.onnx', 'glintr100.onnx'):
            members = [member for member in release.namelist() if Path(member).name == name]
            if len(members) != 1:
                raise ValueError(f'Expected exactly one {name} in AntelopeV2')
            destination = model_dir / name
            with release.open(members[0]) as source, destination.open('wb') as output:
                while chunk := source.read(1024 * 1024):
                    output.write(chunk)


def prepare_crops(images: Path, model_dir: Path, keys: list[str], hashes: dict, threads: int):
    import cv2
    from insightface.model_zoo.model_zoo import ModelRouter
    from insightface.utils.face_align import norm_crop
    from PIL import Image

    detector = ModelRouter(str(model_dir / 'scrfd_10g_bnkps.onnx')).get_model(**ort_options(threads))
    detector.prepare(ctx_id=-1, input_size=(640, 640), det_thresh=0.5)
    crops = np.empty((len(keys), 112, 112, 3), np.uint8)
    audit = []
    for index, key in enumerate(keys):
        raw = (images / key).read_bytes()
        if hashlib.sha256(raw).hexdigest() != hashes[key]:
            raise ValueError(f'SKSF-A image SHA-256 mismatch for {key}')
        with Image.open(io.BytesIO(raw)) as image:
            bgr = np.ascontiguousarray(np.asarray(image.convert('RGB'))[:, :, ::-1])
        boxes, landmarks = detector.detect(bgr)
        valid = [i for i, pts in enumerate(landmarks) if np.isfinite(pts).all()] if landmarks is not None else []
        resolution = 640
        if not valid:
            resolution = 128
            boxes, landmarks = detector.detect(bgr, input_size=(128, 128))
            valid = [i for i, pts in enumerate(landmarks) if np.isfinite(pts).all()] if landmarks is not None else []
        score = None
        if valid:
            areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            chosen = max(valid, key=lambda i: (areas[i], boxes[i, 4]))
            crops[index] = norm_crop(bgr, landmark=landmarks[chosen], image_size=112)
            score = float(boxes[chosen, 4])
        else:
            height, width = bgr.shape[:2]
            edge = min(height, width)
            top, left = (height - edge) // 2, (width - edge) // 2
            square = bgr[top:top + edge, left:left + edge]
            crops[index] = cv2.resize(square, (112, 112), interpolation=cv2.INTER_AREA)
        audit.append({
            'key': key,
            'style': Path(key).parent.name,
            'sha256': hashes[key],
            'detected_faces': len(boxes),
            'detector_score': score,
            'detector_size': resolution if score is not None else None,
            'preprocessing': 'aligned' if score is not None else 'center_square',
        })
        if (index + 1) % 100 == 0 or index + 1 == len(keys):
            print(f'SCRFD {index + 1}/{len(keys)}', flush=True)
    return crops, audit


def batches(crops: np.ndarray, size: int, encode, name: str) -> np.ndarray:
    results = []
    for start in range(0, len(crops), size):
        results.append(encode(crops[start:start + size]))
        if start // size % max(1, 100 // size) == 0 or start + size >= len(crops):
            print(f'{name} {min(start + size, len(crops))}/{len(crops)}', flush=True)
    vectors = np.concatenate(results).astype(np.float64)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if vectors.shape != (len(crops), 512) or not np.isfinite(vectors).all() or not (norms > 0).all():
        raise ValueError(f'Invalid {name} embeddings')
    return vectors / norms


def embed_arcface(crops: np.ndarray, model_dir: Path, threads: int) -> np.ndarray:
    from insightface.model_zoo.model_zoo import ModelRouter

    model = ModelRouter(str(model_dir / 'glintr100.onnx')).get_model(**ort_options(threads))
    model.prepare(ctx_id=-1)
    if tuple(model.input_size) != (112, 112):
        raise ValueError('Unexpected ArcFace input size')
    shape = model.session.get_inputs()[0].shape
    batch = shape[0] if isinstance(shape[0], int) else 16
    print(f'ArcFace input shape {shape}, mean {model.input_mean}, std {model.input_std}', flush=True)
    return batches(crops, batch, lambda imgs: model.get_feat(list(imgs)), ARC)


def embed_adaface(crops: np.ndarray, model_dir: Path, threads: int) -> np.ndarray:
    from safetensors.torch import load_file
    import torch

    directory = model_dir / 'adaface'
    weights = directory / 'model.safetensors'
    if sha_file(weights) != ADAFACE_SHA:
        raise ValueError('AdaFace safetensors SHA-256 differs from the pinned release')
    sys.path.insert(0, str(directory.resolve()))
    try:
        from models.iresnet.model import IR_101
    finally:
        sys.path.pop(0)
    torch.set_num_threads(threads)
    model = IR_101(input_size=(112, 112), output_dim=512).eval()
    state = load_file(str(weights))
    prefix = 'model.net.'
    if not all(key.startswith(prefix) for key in state):
        raise ValueError('Unexpected AdaFace state dictionary layout')
    model.load_state_dict({key.removeprefix(prefix): value for key, value in state.items()}, strict=True)

    @torch.inference_mode()
    def encode(images):
        rgb = np.ascontiguousarray(images[:, :, :, ::-1].transpose(0, 3, 1, 2))
        normalized = torch.from_numpy(rgb).float().div_(127.5).sub_(1)
        return model(normalized).numpy()

    return batches(crops, 16, encode, ADA)


def scores(vectors: np.ndarray, verification, retrieval):
    _, left, right = verification
    gallery, queries, _ = retrieval
    return (vectors[left] * vectors[right]).sum(axis=1), vectors[queries] @ vectors[gallery].T


def blend(first, second):
    return tuple((a + b) * 0.5 for a, b in zip(first, second))


def measure(pair_scores, gallery_scores, labels, truth):
    fpr, tpr, _ = roc_curve(labels, pair_scores, drop_intermediate=False)
    thresholds = (0.3, 0.4, 0.5)
    order = np.argsort(-gallery_scores, axis=1, kind='stable')
    ranks = (order == truth[:, None]).argmax(axis=1) + 1
    result = {
        'TPR@1% FPR': float(tpr[fpr <= 0.01].max()),
        **{f'Acc@{t}': float(np.mean((pair_scores >= t) == labels)) for t in thresholds},
        'AUROC': float(roc_auc_score(labels, pair_scores)),
        'Rank-1': float(np.mean(ranks == 1)),
        'Rank-5': float(np.mean(ranks <= 5)),
        'MRR': float(np.mean(1.0 / ranks)),
    }
    return result, ranks


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=REPO_ROOT, help='Repository root path')
    parser.add_argument('--sksf-images', type=Path, help='Directory containing SKSF-A Photo/ and style1..7/ folders')
    parser.add_argument('--models', type=Path, required=True,
                        help='Directory with antelopev2.zip (or ONNX files) and adaface/model.safetensors')
    parser.add_argument('--work', type=Path, required=True, help='Working directory for aligned crops and embeddings')
    parser.add_argument('--output', type=Path, required=True, help='Output directory for metrics and score tables')
    parser.add_argument('--reference-cache', type=Path,
                        help='Optional directory with cached internal SKSF-A .npz vectors (e.g. kiem_chung_data)')
    parser.add_argument('--threads', type=int, default=6)
    parser.add_argument('--score-only', action='store_true', help='Score previously extracted embeddings in --work')
    args = parser.parse_args()

    args.work.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    images_dir = args.sksf_images or (args.repo / 'SKSF-A_data')
    keys, hashes, pairs, verification, retrieval, pairs_sha = load_protocol(args.repo)
    labels, _, _ = verification
    gallery, queries, truth = retrieval

    base_scores = {}
    ref_cache = args.reference_cache or (args.repo / 'kiem_chung_data')
    if ref_cache.is_dir():
        reference = load_reference(ref_cache, keys)
        if reference:
            base_scores = {name: scores(vectors, verification, retrieval) for name, vectors in reference.items()}
            base_scores[DUAL] = blend(base_scores[STYLEID], base_scores[SOUP])

    if args.score_only:
        with (args.output / 'detector_coverage.csv').open(encoding='utf-8-sig', newline='') as stream:
            detection = list(csv.DictReader(stream))
        if [(row['key'], row['sha256']) for row in detection] != [(key, hashes[key]) for key in keys]:
            raise ValueError('Detector audit does not match the benchmark protocol')
        crops = None
    else:
        extract_antelope(args.models)
        crops, detection = prepare_crops(images_dir, args.models, keys, hashes, args.threads)
        np.save(args.work / 'crops_bgr.npy', crops, allow_pickle=False)
        write_csv(args.output / 'detector_coverage.csv', detection)

    for name, encoder in [(ARC, embed_arcface), (ADA, embed_adaface)]:
        path = args.work / f'{name.split()[0].lower()}_vectors.npy'
        if args.score_only:
            vectors = np.load(path, allow_pickle=False)
            if vectors.shape != (len(keys), 512) or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5):
                raise ValueError(f'Invalid previously extracted embeddings for {name}')
        else:
            vectors = encoder(crops, args.models, args.threads)
            np.save(path, vectors, allow_pickle=False)
        base_scores[name] = scores(vectors, verification, retrieval)

    if STYLEID in base_scores:
        base_scores[FUSION] = blend(base_scores[STYLEID], base_scores[ADA])

    metric_rows, pair_columns, rank_columns = [], {}, {}
    for name, readouts in base_scores.items():
        metrics, ranks = measure(*readouts, labels, truth)
        metric_rows.append({'model': name, **metrics})
        pair_columns[name] = readouts[0]
        rank_columns[name] = ranks

    write_csv(args.output / 'metrics.csv', metric_rows)
    write_csv(args.output / 'verification_scores.csv', [
        {
            'pair_id': row.get('pair_id', f'sksf-{i:04d}'),
            'left': row['left'],
            'right': row['right'],
            'label': row['label'],
            'style': Path(row['right']).parent.name,
            **{name: values[i] for name, values in pair_columns.items()},
        }
        for i, row in enumerate(pairs)
    ])
    write_csv(args.output / 'retrieval_ranks.csv', [
        {
            'query': keys[index],
            'correct_gallery': keys[gallery[truth[i]]],
            **{name: values[i] for name, values in rank_columns.items()},
        }
        for i, index in enumerate(queries)
    ])

    coverage = Counter((row['style'], row['preprocessing']) for row in detection)
    versions = {}
    for pkg in ('torch', 'insightface', 'onnxruntime', 'numpy', 'scikit-learn', 'Pillow'):
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = None

    result = {
        'metrics': metric_rows,
        'coverage': {
            style: {mode: coverage[style, mode] for mode in ('aligned', 'center_square')}
            for style in sorted({row['style'] for row in detection})
        },
        'protocol': {
            'notebook': NOTEBOOK,
            'notebook_sha256': sha_file(args.repo / NOTEBOOK),
            'pairs_sha256': pairs_sha,
            'verification_pairs': len(pairs),
            'gallery': len(gallery),
            'queries': len(queries),
            'image_hashes_verified': len(keys),
            'single_view': True,
            'detector': 'AntelopeV2 SCRFD 10G, 640x640 then 128x128 on misses, confidence 0.5, largest area then confidence',
            'onnx_cpu_threads': args.threads,
            'fallback': 'Centered square with side equal to shorter image edge, INTER_AREA to 112x112',
            'aligned_size': 112,
            'arcface_release_sha256': ANTELOPE_SHA,
            'arcface_onnx_sha256': sha_file(args.models / 'glintr100.onnx') if (args.models / 'glintr100.onnx').is_file() else None,
            'detector_onnx_sha256': sha_file(args.models / 'scrfd_10g_bnkps.onnx') if (args.models / 'scrfd_10g_bnkps.onnx').is_file() else None,
            'adaface_revision': ADAFACE_REVISION,
            'adaface_safetensors_sha256': ADAFACE_SHA,
            'script_sha256': sha_file(Path(__file__)),
            'versions': versions,
        },
    }
    (args.output / 'results.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
