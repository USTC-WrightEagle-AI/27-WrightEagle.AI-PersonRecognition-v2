#!/usr/bin/env python3
"""Compare PyTorch and local TensorRT YOLO-Pose tracking on the same image.

Times include preprocessing, inference, postprocessing and ByteTrack, with
CUDA synchronization. They exclude camera capture, ROS transport and drawing.
The matched-square comparison also checks detection and keypoint agreement.
"""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from ultralytics import YOLO

PACKAGE = Path(__file__).resolve().parents[1]


def run(weights, frame, rect, rounds, warmup):
    model = YOLO(str(weights), task='pose')
    timings = []
    result = None
    for index in range(rounds + warmup):
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = model.track(frame, imgsz=640, device=0, conf=0.35,
                             persist=True, tracker='bytetrack.yaml',
                             rect=rect, verbose=False)[0]
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1000
        if index >= warmup:
            timings.append(elapsed)
    output = {
        'median_ms': float(np.median(timings)),
        'p95_ms': float(np.percentile(timings, 95)),
        'fps_from_mean_latency': 1000 / float(np.mean(timings)),
        'people': len(result.boxes),
        'boxes': result.boxes.xyxy.cpu().numpy().tolist(),
        'keypoints': result.keypoints.data.cpu().numpy().tolist(),
    }
    del model
    torch.cuda.empty_cache()
    return output


def agreement(reference, candidate):
    remaining = set(range(len(candidate['boxes'])))
    overlaps, deviations = [], []
    for index, box in enumerate(reference['boxes']):
        a = np.asarray(box)
        choices = []
        for other in remaining:
            b = np.asarray(candidate['boxes'][other])
            intersection = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
            union = (a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod() - intersection
            choices.append((float(intersection / max(union, 1e-9)), other))
        if not choices:
            continue
        iou, other = max(choices)
        if iou < 0.5:
            continue
        remaining.remove(other)
        overlaps.append(iou)
        a = np.asarray(reference['keypoints'][index])
        b = np.asarray(candidate['keypoints'][other])
        visible = (a[:, 2] >= .5) & (b[:, 2] >= .5)
        deviations.extend(np.linalg.norm(a[visible, :2] - b[visible, :2], axis=1).tolist())
    return {
        'reference_people': reference['people'], 'engine_people': candidate['people'],
        'matched_people_iou_0_5': len(overlaps),
        'mean_box_iou': float(np.mean(overlaps)) if overlaps else None,
        'visible_keypoint_median_error_px': float(np.median(deviations)) if deviations else None,
        'visible_keypoint_p95_error_px': float(np.percentile(deviations, 95)) if deviations else None,
        'scope': 'Agreement on one test image; not a dataset accuracy evaluation',
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pt', type=Path, default=PACKAGE / 'models/yolov8n-pose.pt')
    parser.add_argument('--engine', type=Path, default=PACKAGE / 'models/yolov8n-pose-local-fp16.engine')
    parser.add_argument('--rounds', type=int, default=100)
    parser.add_argument('--warmup', type=int, default=20)
    args = parser.parse_args()
    if args.rounds < 1 or args.warmup < 0:
        parser.error('rounds must be positive and warmup nonnegative')
    frame = cv2.imread(str(args.image))
    if frame is None:
        parser.error(f'Cannot read {args.image}')
    frame = cv2.resize(frame, (1280, 720))
    torch.set_num_threads(4)
    report = {'gpu': torch.cuda.get_device_name(), 'image_shape': list(frame.shape),
              'torch': torch.__version__, 'ultralytics': version('ultralytics'),
              'tensorrt': version('tensorrt-cu12'),
              'pt_sha256': hashlib.sha256(args.pt.read_bytes()).hexdigest(),
              'engine_sha256': hashlib.sha256(args.engine.read_bytes()).hexdigest(),
              'image_sha256': hashlib.sha256(args.image.read_bytes()).hexdigest(),
              'rounds': args.rounds, 'warmup': args.warmup,
              'scope': __doc__, 'measurements': {}}
    for name, weights, rect in [
        ('pt_native_rectangle', args.pt, True),
        ('engine_static_square', args.engine, True),
        ('pt_matched_square', args.pt, False),
    ]:
        item = run(weights, frame, rect, args.rounds, args.warmup)
        report['measurements'][name] = item
        print(name, {k: item[k] for k in ('median_ms', 'p95_ms', 'people')}, flush=True)
    report['agreement'] = agreement(report['measurements']['pt_matched_square'],
                                    report['measurements']['engine_static_square'])
    # Keep only numerical validation metrics; no images or person coordinates are saved.
    for item in report['measurements'].values():
        item.pop('boxes')
        item.pop('keypoints')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print('Agreement:', report['agreement'])
    print('Report:', args.output)


if __name__ == '__main__':
    main()
