#!/usr/bin/env python3
"""
Improved model training script.
Trains Anchor2PerceiverIO with consistency loss and noise augmentation.
Usage:
    python train_improved.py
    python train_improved.py --noise-std 0.1 --consistency-weight 0.2
    python train_improved.py --epochs 50
"""

import argparse
import os
import sys
from pathlib import Path

import extract_features

CODE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = CODE_DIR / "processed_data"

ALL_VIDEOS = extract_features.VIDEO_NAMES

TEST_VIDEOS = [
    "interaction_20260306_072344.mp4",
    "interaction_20260227_122606.mp4",
    "interaction_20260227_122952.mp4",
    "interaction_20260227_123354.mp4",
    "interaction_20260227_124559.mp4",
    "interaction_20260227_123745.mp4",
    "interaction_20260306_082346.mp4",
    "interaction_20260306_083107.mp4",
    "interaction_20260306_083434.mp4",
    "interaction_20260306_084406.mp4",
    "interaction_20260306_084853.mp4",
    "interaction_20260306_085830.mp4",
    "interaction_20260306_090441.mp4",
]
TRAIN_VIDEOS = [v for v in ALL_VIDEOS if v not in TEST_VIDEOS]


def main():
    parser = argparse.ArgumentParser(description="Improved model training with noise robustness")
    parser.add_argument("--noise-std", type=float, default=0.05,
                        help="Noise augmentation std for training")
    parser.add_argument("--consistency-weight", type=float, default=0.1,
                        help="Weight for consistency loss")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Override number of epochs")
    parser.add_argument("--dropout-prob", type=float, default=0.15,
                        help="Modality dropout probability")
    parser.add_argument("--skip-extraction", action="store_true",
                        help="Skip feature extraction")
    args = parser.parse_args()

    # Step 1: Feature extraction
    if not args.skip_extraction:
        print("=" * 60)
        print("Feature Extraction")
        print("=" * 60)
        extract_features.extract_all(TRAIN_VIDEOS, skip_if_exist=True)

    # Step 2: Set env vars for improved training
    os.environ["SMART_AR_SKIP_TEST_EVAL"] = "1"
    os.environ["IMPROVED_REAL_SCENE_A2_MODEL_DIM"] = "128"
    if args.epochs is not None:
        os.environ["IMPROVED_REAL_SCENE_A2_EPOCHS"] = str(args.epochs)

    # Step 3: Monkey-patch training to add improvements
    os.environ["IMPROVEMENTS_NOISE_STD"] = str(args.noise_std)
    os.environ["IMPROVEMENTS_CONSISTENCY_WEIGHT"] = str(args.consistency_weight)
    os.environ["IMPROVEMENTS_DROPOUT_PROB"] = str(args.dropout_prob)

    # Step 4: Run improved training
    import train_and_test as improved
    improved.main()


if __name__ == "__main__":
    main()
