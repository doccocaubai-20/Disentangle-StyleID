"""Evaluate ArtFace-Fusion (Poh et al., ICCV Workshop 2025) on locked SKSF-A.

Reproduces the ArtFace-Fusion rows in Tables 1 and 2 of the Disentangle-StyleID
manuscript on the exact locked 1,876-pair verification split and 134-gallery /
938-query retrieval split.

Combines three L2-normalized branches on the same 112x112 SCRFD-aligned crops
produced by evaluate_sksfa_arcface_adaface.py:
  1. ArtFace CLIP-LoRA (768D)
  2. Base AntelopeV2 IResNet100 (512D, parity-checked against ONNX embeddings)
  3. ArtFace tuned IResNet100 (512D)
Concatenates the three normalized embeddings and renormalizes to unit norm.
"""
import argparse
import csv
from importlib import metadata
import json
from pathlib import Path
import shutil
import sys
from zipfile import ZipFile

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_sksfa_arcface_adaface import REPO_ROOT, load_protocol, measure, scores, sha_file, write_csv


NAME = 'ArtFace-Fusion'
EXPECTED = {
    'Fusion.zip': '4d86c4ae174faf9acef1ebefc88957d068ce6d789684ef28fda4e8e562c42ba4',
    'pytorch_model.bin': 'ec89c7b09c749a60aae3c9cd910516f24b58214a7df060b48962d14c469cfbf0',
    'crops_bgr.npy': '4b1ef223cac6e8be08e7383bedc9abef7b7292ef4b3eb64b9fdd8b689d480c0d',
    'arcface_vectors.npy': '13cdf83d3dcd2b1d9f5a81ca807f9541c2809f02978dd2599f7a7d938a495a8b',
}
FUSION_REVISION = 'e5795d88809711f1c5805a7a10a793aedc0f48ec'
CLIP_REVISION = '57c216476eefef5ab752ec549e440a49ae4ae5f3'
SPACE_REVISION = '74879e610e9216eabefa8a70e006fd752a4a0162'


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def extract_weights(archive: Path, work: Path) -> None:
    with ZipFile(archive) as source:
        for member in (
            'CLIP-LoRA/adapter_config.json',
            'CLIP-LoRA/adapter_model.safetensors',
            'IResNet100-Tuned/IResNet100-Tuned.pth',
        ):
            destination = work / member
            destination.parent.mkdir(parents=True, exist_ok=True)
            with source.open(member) as raw, destination.open('wb') as output:
                shutil.copyfileobj(raw, output, length=1024 * 1024)


def encode_batches(model, preprocess, crops: np.ndarray, size: int, name: str, dimensions: int) -> np.ndarray:
    vectors = []
    with torch.inference_mode():
        for start in range(0, len(crops), size):
            x = preprocess(crops[start:start + size])
            vectors.append(model(x).cpu().numpy())
            if start // size % max(1, 100 // size) == 0 or start + size >= len(crops):
                print(f'{name}: {min(start + size, len(crops))}/{len(crops)}', flush=True)
    vectors = np.concatenate(vectors).astype(np.float64)
    norm = np.linalg.norm(vectors, axis=1, keepdims=True)
    if vectors.shape != (len(crops), dimensions) or not np.isfinite(vectors).all() or not (norm > 0).all():
        raise ValueError(f'Invalid {name} embeddings: {vectors.shape}')
    return vectors / norm


def rgb_nchw(crops: np.ndarray) -> torch.Tensor:
    rgb = np.ascontiguousarray(crops[:, :, :, ::-1].transpose(0, 3, 1, 2))
    return torch.from_numpy(rgb).float().div_(255).sub_(0.5).div_(0.5)


def tuned_iresnet(onnx_path: Path, state_path: Path, crops: np.ndarray, cached_base: np.ndarray, size: int):
    import onnx
    from onnx2torch import convert

    print('Converting official AntelopeV2 IResNet100 ONNX to PyTorch', flush=True)
    model = convert(onnx.load(str(onnx_path))).eval()
    check_indexes = np.linspace(0, len(crops) - 1, 8, dtype=int)
    check = encode_batches(model, rgb_nchw, crops[check_indexes], size, 'IResNet100 base parity', 512)
    error = float(np.max(np.abs(check - cached_base[check_indexes])))
    if error > 2e-5:
        raise ValueError(f'Base ArtFace IResNet100 differs from cached ArcFace branch: {error}')
    print(f'Base IResNet100 parity max abs error: {error:.2g}', flush=True)
    model.load_state_dict(torch.load(state_path, map_location='cpu', weights_only=True), strict=True)
    vectors = encode_batches(model, rgb_nchw, crops, size, 'ArtFace IResNet100 tuned', 512)
    return vectors, error


def clip_lora(clip_dir: Path, adapter: Path, space: Path, crops: np.ndarray, size: int) -> np.ndarray:
    from peft import PeftModel

    sys.path.insert(0, str(space))
    try:
        from lib.models import CLIPModel
    finally:
        sys.path.pop(0)
    official = CLIPModel(checkpoint=str(clip_dir))
    wrapper, _ = official.torch()
    model = PeftModel.from_pretrained(wrapper, str(adapter), is_trainable=False).eval()

    def preprocess(images):
        rgb = [np.ascontiguousarray(image[:, :, ::-1]) for image in images]
        return official.processor(images=rgb, return_tensors='pt')['pixel_values']

    return encode_batches(model, preprocess, crops, size, 'ArtFace CLIP-LoRA', 768)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=REPO_ROOT, help='Repository root path')
    parser.add_argument('--models', type=Path, required=True,
                        help='Directory containing model/Fusion.zip, clip/pytorch_model.bin, and space/ (ArtFace repo)')
    parser.add_argument('--baseline-output', type=Path, required=True,
                        help='Output directory from evaluate_sksfa_arcface_adaface.py (contains results.json & detector_coverage.csv)')
    parser.add_argument('--baseline-work', type=Path, required=True,
                        help='Working directory from evaluate_sksfa_arcface_adaface.py (contains crops_bgr.npy & arcface_vectors.npy)')
    parser.add_argument('--antelope', type=Path, required=True, help='Path to glintr100.onnx')
    parser.add_argument('--work', type=Path, required=True, help='Working directory for extracted ArtFace artifacts')
    parser.add_argument('--output', type=Path, required=True, help='Output directory for ArtFace-Fusion results')
    parser.add_argument('--threads', type=int, default=6)
    parser.add_argument('--batch-size', type=int, default=16)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    args.output.mkdir(parents=True, exist_ok=True)
    args.work.mkdir(parents=True, exist_ok=True)

    baseline = json.loads((args.baseline_output / 'results.json').read_text(encoding='utf-8'))
    keys, hashes, pairs, verification, retrieval, pairs_sha = load_protocol(args.repo)
    detector = read_csv(args.baseline_output / 'detector_coverage.csv')
    if (
        [(row['key'], row['sha256']) for row in detector] != [(key, hashes[key]) for key in keys]
        or baseline['protocol']['pairs_sha256'] != pairs_sha
    ):
        raise ValueError('Aligned inputs do not match the locked SKSF-A protocol')

    files = (
        args.models / 'model/Fusion.zip',
        args.models / 'clip/pytorch_model.bin',
        args.baseline_work / 'crops_bgr.npy',
        args.baseline_work / 'arcface_vectors.npy',
    )
    for path in files:
        if sha_file(path) != EXPECTED[path.name]:
            raise ValueError(f'Unexpected SHA-256 for {path.name}')
    if baseline['protocol'].get('arcface_onnx_sha256') and sha_file(args.antelope) != baseline['protocol']['arcface_onnx_sha256']:
        raise ValueError('AntelopeV2 ONNX differs from the previously verified checkpoint')

    archive, _, crop_path, arc_path = files
    extract_weights(archive, args.work)
    crops = np.load(crop_path, allow_pickle=False)
    arc = np.load(arc_path, allow_pickle=False)
    if crops.shape != (len(keys), 112, 112, 3) or arc.shape != (len(keys), 512):
        raise ValueError('Unexpected input crop or baseline embedding dimensions')
    print('Verified model hashes, 1,072 crop keys, and 1,876 locked pairs', flush=True)

    tuned, error = tuned_iresnet(
        args.antelope,
        args.work / 'IResNet100-Tuned/IResNet100-Tuned.pth',
        crops,
        arc,
        args.batch_size,
    )
    np.save(args.work / 'iresnet_tuned.npy', tuned, allow_pickle=False)
    clip = clip_lora(
        (args.models / 'clip').resolve(),
        (args.work / 'CLIP-LoRA').resolve(),
        (args.models / 'space').resolve(),
        crops,
        args.batch_size,
    )
    np.save(args.work / 'clip_lora.npy', clip, allow_pickle=False)

    embeddings = np.concatenate([clip, arc, tuned], axis=1)
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
    labels, _, _ = verification
    gallery, queries, truth = retrieval
    pair_scores, gallery_scores = scores(embeddings, verification, retrieval)
    metrics, ranks = measure(pair_scores, gallery_scores, labels, truth)

    write_csv(args.output / 'metrics.csv', baseline['metrics'] + [{'model': NAME, **metrics}])
    write_csv(args.output / 'verification_scores.csv', [
        {
            'pair_id': row.get('pair_id', f'sksf-{i:04d}'),
            'left': row['left'],
            'right': row['right'],
            'label': row['label'],
            NAME: pair_scores[i],
        }
        for i, row in enumerate(pairs)
    ])
    write_csv(args.output / 'retrieval_ranks.csv', [
        {'query': keys[index], 'correct_gallery': keys[gallery[truth[i]]], NAME: ranks[i]}
        for i, index in enumerate(queries)
    ])

    versions = {}
    for pkg in ('torch', 'transformers', 'peft', 'onnx2torch', 'onnx', 'numpy'):
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = None

    result = {
        'metrics': [{'model': NAME, **metrics}],
        'coverage': baseline['coverage'],
        'protocol': {
            'notebook': baseline['protocol']['notebook'],
            'pairs_sha256': pairs_sha,
            'verification_pairs': len(pairs),
            'gallery': len(gallery),
            'queries': len(queries),
            'input_images': len(crops),
            'detector': baseline['protocol']['detector'],
            'fallback': baseline['protocol']['fallback'],
            'artface_revision': FUSION_REVISION,
            'clip_revision': CLIP_REVISION,
            'inference_source_revision': SPACE_REVISION,
            'fusion': 'L2-normalized CLIP-LoRA 768D, original IResNet100 512D and tuned IResNet100 512D; concatenate and renormalize',
            'base_iresnet': 'cached ONNX Runtime embeddings from the same crops; sample checked against official torch conversion',
            'base_parity_max_abs_error_8_images': error,
            'script_sha256': sha_file(Path(__file__)),
            'baseline_result_sha256': sha_file(args.baseline_output / 'results.json'),
            'input_sha256': EXPECTED,
            'iresnet_onnx_sha256': sha_file(args.antelope),
            'versions': versions,
        },
    }
    (args.output / 'results.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
