#!/usr/bin/env python3
"""Compute 14-class (or configurable) inverse-frequency weights for YOLO labels.

Baseline equivalence: set cls_fl_gamma: 0.0 and remove cls_weights (or set null).
1 epoch Kaggle smoke: WANDB_MODE=disabled python train.py --epochs 1 --hyp data/hyp.focal.yaml
--project /kaggle/working/runs/train --name focal_loss_smoke
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import yaml


NUM_CLASSES = 14


def count_classes(labels_dir, nc=NUM_CLASSES):
    labels_dir = Path(labels_dir)
    if not labels_dir.exists():
        raise ValueError("labels directory does not exist: %s" % labels_dir)
    if not labels_dir.is_dir():
        raise ValueError("labels path is not a directory: %s" % labels_dir)
    label_paths = sorted(labels_dir.rglob('*.txt'))
    if not label_paths:
        raise ValueError("labels directory contains no .txt files: %s" % labels_dir)
    counts = np.zeros(nc, dtype=np.int64)
    invalid = 0
    for label_path in label_paths:
        try:
            lines = label_path.read_text().splitlines()
        except OSError as exc:
            print('WARNING: could not read %s: %s' % (label_path, exc), file=sys.stderr)
            continue
        for line_number, line in enumerate(lines, 1):
            fields = line.split()
            if not fields:
                continue
            if len(fields) != 5:
                print('WARNING: %s:%d has %d fields; YOLO labels require 5; skipping'
                      % (label_path, line_number, len(fields)), file=sys.stderr)
                invalid += 1
                continue
            try:
                class_id = int(fields[0])
                coords = [float(value) for value in fields[1:]]
            except ValueError as exc:
                print('WARNING: %s:%d has non-numeric class ID or coordinates (%s); skipping'
                      % (label_path, line_number, exc), file=sys.stderr)
                invalid += 1
                continue
            if class_id < 0 or class_id >= nc:
                print('WARNING: %s:%d contains out-of-range class ID %d (valid range 0..%d); skipping'
                      % (label_path, line_number, class_id, nc - 1), file=sys.stderr)
                invalid += 1
                continue
            if not all(math.isfinite(value) for value in coords):
                print('WARNING: %s:%d contains non-finite coordinates; skipping'
                      % (label_path, line_number), file=sys.stderr)
                invalid += 1
                continue
            x, y, width, height = coords
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 and
                    0.0 < width <= 1.0 and 0.0 < height <= 1.0):
                print('WARNING: %s:%d contains out-of-range YOLO coordinates %s; skipping'
                      % (label_path, line_number, coords), file=sys.stderr)
                invalid += 1
                continue
            counts[class_id] += 1
    for class_id, count in enumerate(counts):
        if count == 0:
            print('WARNING: class %d has count == 0' % class_id, file=sys.stderr)
    if invalid:
        print('WARNING: skipped %d invalid/out-of-range label entries' % invalid, file=sys.stderr)
    if counts.sum() == 0:
        raise ValueError("total instance counts across all classes are zero")
    return counts


def compute_weights(counts, power=0.5, max_weight=10.0):
    counts = np.asarray(counts, dtype=np.float64)
    weights = (counts.max() / np.maximum(counts, 1)) ** power
    weights = np.minimum(weights, max_weight)
    weights /= weights.mean()
    return weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--labels', default='data/train/labels', help='root directory containing YOLO *.txt labels')
    parser.add_argument('--hyp-in', required=True, help='input hyperparameters YAML')
    parser.add_argument('--hyp-out', required=True, help='output hyperparameters YAML')
    parser.add_argument('--nc', type=int, default=NUM_CLASSES)
    parser.add_argument('--power', type=float, default=0.5)
    parser.add_argument('--max-weight', type=float, default=10.0)
    parser.add_argument('--gamma', type=float, default=1.5, help='class focal-loss gamma')
    args = parser.parse_args()

    try:
        counts = count_classes(args.labels, args.nc)
        weights = compute_weights(counts, args.power, args.max_weight)
    except ValueError as exc:
        parser.error(str(exc))
    with open(args.hyp_in, 'r') as f:
        hyp = yaml.safe_load(f) or {}
    hyp['cls_fl_gamma'] = args.gamma
    rounded_weights = [round(float(weight), 4) for weight in weights]
    rounded_mean = float(np.mean(rounded_weights))
    if abs(rounded_mean - 1.0) > 1e-3:
        correction = args.nc - sum(rounded_weights)
        adjusted_last = rounded_weights[-1] + correction
        if adjusted_last > 0:
            rounded_weights[-1] = round(adjusted_last, 4)
            print('NOTE: adjusted final rounded weight to make post-rounding mean 1.0',
                  file=sys.stderr)
        else:
            print('WARNING: rounding drift %.6f could not be corrected by the final weight'
                  % (rounded_mean - 1.0), file=sys.stderr)
    hyp['cls_weights'] = rounded_weights
    hyp['fl_gamma'] = 0.0
    hyp_out = Path(args.hyp_out)
    hyp_out.parent.mkdir(parents=True, exist_ok=True)
    with hyp_out.open('w') as f:
        yaml.safe_dump(hyp, f, sort_keys=False)
    print('class counts:', counts.tolist())
    print('class weights:', hyp['cls_weights'])
    print('post-rounding mean:', float(np.mean(hyp['cls_weights'])))
    print('wrote:', hyp_out)


if __name__ == '__main__':
    main()
