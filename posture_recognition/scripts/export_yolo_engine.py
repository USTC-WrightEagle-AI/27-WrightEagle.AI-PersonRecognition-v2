#!/usr/bin/env python3
"""Build a local FP16 TensorRT pose engine without replacing the Jetson engine."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile


PACKAGE = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, default=PACKAGE / 'models/yolov8n-pose.pt')
    parser.add_argument('--output', type=Path, default=PACKAGE / 'models/yolov8n-pose-local-fp16.engine')
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--workspace', type=float, default=2.0, help='TensorRT workspace in GiB')
    args = parser.parse_args()
    import tensorrt
    import torch
    import ultralytics
    from ultralytics import YOLO

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='person-yolo-export-') as temporary:
        weights = Path(temporary) / args.weights.name
        shutil.copy2(args.weights, weights)
        exported = YOLO(str(weights), task='pose').export(
            format='engine', imgsz=args.imgsz, batch=1, device=args.device,
            half=True, dynamic=False, simplify=False, opset=17,
            workspace=args.workspace)
        shutil.copy2(exported, args.output)
    metadata = {
        'gpu': torch.cuda.get_device_name(args.device),
        'compute_capability': list(torch.cuda.get_device_capability(args.device)),
        'tensorrt': tensorrt.__version__, 'torch': torch.__version__,
        'ultralytics': ultralytics.__version__, 'precision': 'fp16',
        'imgsz': args.imgsz, 'batch': 1, 'dynamic': False,
        'source_sha256': hashlib.sha256(args.weights.read_bytes()).hexdigest(),
        'engine_sha256': hashlib.sha256(args.output.read_bytes()).hexdigest(),
    }
    args.output.with_suffix('.engine.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(f'Local engine: {args.output}')


if __name__ == '__main__':
    main()
