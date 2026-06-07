#!/usr/bin/env python
"""Export a trained Follower checkpoint to ONNX for C++ inference.

Usage:
  python export_to_onnx.py experiments/train_dir_tp/exp_tp_tp0.2_rw-0.02 [--best]

  --best: Use the best checkpoint (best_*.pth) instead of latest (checkpoint_*.pth)
"""
import argparse
import glob
from pathlib import Path

from follower.inference import FollowerInference, FollowerInferenceConfig


def main():
    parser = argparse.ArgumentParser(description='Export Follower checkpoint to ONNX')
    parser.add_argument('exp_dir', type=str,
                        help='Experiment directory (e.g. experiments/train_dir_tp/exp_tp_tp0.2_rw-0.02)')
    parser.add_argument('--best', action='store_true',
                        help='Use best checkpoint instead of latest')
    args = parser.parse_args()

    exp_dir = Path(args.exp_dir).resolve()
    if not exp_dir.is_dir():
        raise FileNotFoundError(f'Experiment directory not found: {exp_dir}')

    exp_name = exp_dir.name
    out_onnx = exp_dir / f'{exp_name}.onnx'

    custom_weights = None
    if args.best:
        best_files = sorted(glob.glob(str(exp_dir / 'checkpoint_p0' / 'best_*.pth')))
        if best_files:
            custom_weights = best_files[0]
            print(f'Using best checkpoint: {custom_weights}')
        else:
            print('Warning: No best_*.pth found, falling back to latest')

    cfg = FollowerInferenceConfig(
        path_to_weights=str(exp_dir),
        custom_path_to_weights=custom_weights,
        device='cpu',
    )
    inference = FollowerInference(cfg)
    inference.to_onnx(str(out_onnx))
    print(f'Saved: {out_onnx}')


if __name__ == '__main__':
    main()
