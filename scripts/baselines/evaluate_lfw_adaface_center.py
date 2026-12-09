"""Incremental center-face re-alignment for an existing largest-face LFW AdaFace cache.

Given a completed run from `evaluate_lfw_adaface.py --face-selection largest`,
re-aligns only images with multiple detected faces using the center-nearest
bounding box rule and updates the affected AdaFace embeddings to reproduce
Table 4 of the Disentangle-StyleID manuscript.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_lfw_adaface import (
    ADA,
    ADAFACE_SHA,
    DETECTOR_SHA,
    FUSION,
    REPO_ROOT,
    STYLEID,
    evaluate,
    protocol,
    reference_scores,
    sha_file,
    write_csv,
    write_json,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=REPO_ROOT)
    parser.add_argument('--models', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True, help='Completed first LFW run work directory')
    parser.add_argument('--prior-output', type=Path, required=True, help='Output directory of the largest-face run')
    parser.add_argument('--output', type=Path, required=True, help='Output directory for center-face metrics')
    parser.add_argument('--reference-cache', type=Path, help='Optional directory with cached internal LFW score CSVs')
    parser.add_argument('--threads', type=int, default=6)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    previous = json.loads((args.prior_output / 'results.json').read_text(encoding='utf-8'))
    if previous['status'] != 'complete':
        raise ValueError('A complete prior run is required')

    pairs, keys, left, right, pair_sha = protocol(args.repo)
    labels = np.array([int(p['label']) for p in pairs])
    folds = np.array([int(p['fold']) for p in pairs])
    ref_cache = args.reference_cache or (args.repo / 'kiem_chung_data')
    references, _ = reference_scores(ref_cache, pairs) if ref_cache.is_dir() else ({}, {})

    audit = json.loads((args.prior_output / 'image_audit.json').read_text(encoding='utf-8'))
    if [row['key'] for row in audit] != keys or pair_sha != previous['protocol']['pairs_sha256']:
        raise ValueError('Saved image order differs from the locked LFW protocol')
    if sha_file(args.work / 'crops_bgr.npy') != previous['aligned_crops_sha256']:
        raise ValueError('Previous crop cache changed')
    with np.load(args.work / 'embedding_progress.npz', allow_pickle=False) as saved:
        if int(saved['done']) != len(keys):
            raise ValueError('Previous AdaFace embeddings are incomplete')
        vectors = saved['vectors'].copy()

    weights = args.models / 'adaface/model.safetensors'
    detector_path = args.models / 'scrfd_10g_bnkps.onnx'
    if sha_file(weights) != ADAFACE_SHA or sha_file(detector_path) != DETECTOR_SHA:
        raise ValueError('AdaFace or SCRFD model differs from the pinned release')

    import onnxruntime as ort
    from insightface.model_zoo.model_zoo import ModelRouter
    from insightface.utils.face_align import norm_crop

    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    detector = ModelRouter(str(detector_path)).get_model(providers=['CPUExecutionProvider'], sess_options=options)
    detector.prepare(ctx_id=-1, input_size=(640, 640), det_thresh=0.5)

    multi = [i for i, row in enumerate(audit) if row['detected_faces'] > 1]
    changed, crops, decisions = [], [], []
    started = time.monotonic()
    for position, index in enumerate(multi):
        row = audit[index]
        image_path = args.work / 'images' / row['key']
        if sha_file(image_path) != row['image_sha256']:
            raise ValueError(f'Input image changed: {row["key"]}')
        with Image.open(image_path) as image:
            bgr = np.ascontiguousarray(np.asarray(image.convert('RGB'))[:, :, ::-1])
        boxes, landmarks = detector.detect(bgr, input_size=(row['detector_size'], row['detector_size']))
        valid = [i for i, points in enumerate(landmarks) if np.isfinite(points).all()]
        if len(boxes) != row['detected_faces'] or not valid:
            raise ValueError(f'Detection differs from prior run: {row["key"]}')
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        centers = (boxes[:, :2] + boxes[:, 2:4]) * 0.5
        distances = ((centers - np.array([bgr.shape[1], bgr.shape[0]]) * 0.5) ** 2).sum(axis=1)
        selected = min(valid, key=lambda i: (distances[i], -areas[i], -boxes[i, 4]))
        old_points = np.asarray(row['landmarks'])
        differs = not np.allclose(old_points, landmarks[selected], rtol=0, atol=1e-4)
        decisions.append({
            'key': row['key'],
            'changed': differs,
            'candidate_boxes': boxes.tolist(),
            'candidate_landmarks': landmarks.tolist(),
            'selected_index': int(selected),
            'selected_center_squared_distance': float(distances[selected]),
        })
        if differs:
            changed.append(index)
            crops.append(norm_crop(bgr, landmark=landmarks[selected], image_size=112))
            row.update(confidence=float(boxes[selected, 4]), landmarks=landmarks[selected].tolist())
        if (position + 1) % 250 == 0 or position + 1 == len(multi):
            print(f'Center-face alignment {position + 1}/{len(multi)}, changed {len(changed)}, '
                  f'{time.monotonic() - started:.0f}s', flush=True)

    import torch
    from safetensors.torch import load_file

    sys.path.insert(0, str((args.models / 'adaface').resolve()))
    try:
        from models.iresnet.model import IR_101
    finally:
        sys.path.pop(0)
    torch.set_num_threads(args.threads)
    model = IR_101(input_size=(112, 112), output_dim=512).eval()
    state = load_file(str(weights))
    prefix = 'model.net.'
    if not all(key.startswith(prefix) for key in state):
        raise ValueError('Unexpected AdaFace state layout')
    model.load_state_dict({key.removeprefix(prefix): value for key, value in state.items()}, strict=True)

    with torch.inference_mode():
        for start in range(0, len(changed), 16):
            chunk = np.stack(crops[start:start + 16])
            rgb = np.ascontiguousarray(chunk[:, :, :, ::-1].transpose(0, 3, 1, 2))
            embedding = model(torch.from_numpy(rgb).float().div_(127.5).sub_(1)).numpy().astype(np.float64)
            norms = np.linalg.norm(embedding, axis=1, keepdims=True)
            if not np.isfinite(embedding).all() or not (norms > 0).all():
                raise ValueError('Invalid AdaFace output')
            vectors[changed[start:start + 16]] = embedding / norms
            if start % 128 == 0 or start + 16 >= len(changed):
                print(f'Updated AdaFace {min(start + 16, len(changed))}/{len(changed)}', flush=True)

    np.savez_compressed(args.work / 'center_face_vectors.npz', keys=np.array(keys), vectors=vectors, changed=np.array(changed))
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
    write_json(args.output / 'image_audit.json', audit)
    write_json(args.output / 'center_face_decisions.json', decisions)
    write_csv(
        args.output / 'detector_coverage.csv',
        [{key: value for key, value in row.items() if key != 'landmarks'} for row in audit],
    )

    plan = dict(
        previous['protocol'],
        detector='SCRFD 10G 640x640, then 128x128 on misses, threshold 0.5; '
                 'select bbox center nearest the image center, then largest area and confidence',
        source_first_run_sha256=sha_file(args.prior_output / 'results.json'),
    )
    results = {
        'status': 'complete',
        'metrics': metric_rows,
        'protocol': plan,
        'script_sha256': sha_file(Path(__file__)),
        'coverage': dict(Counter(row['preprocessing'] for row in audit)),
        'selection_check': {
            'multi_face_images': len(multi),
            'changed_selected_face': len(changed),
            'rule': 'minimum squared bbox-center distance to image center',
            'inference_images_updated': len(changed),
            'before_metrics': previous['metrics'],
        },
        'image_manifest_sha256': sha_file(args.output / 'image_audit.json'),
    }
    write_json(args.output / 'results.json', results)
    print(json.dumps(metric_rows, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
