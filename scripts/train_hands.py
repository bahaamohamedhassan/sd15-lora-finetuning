"""
train_hands.py
---------------
LoRA training for realistic hand generation.
RTX 3060 6GB optimized.

Usage:
    python train_hands.py
    python train_hands.py --skip_download
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--skip_download", action="store_true")
    p.add_argument("--max_images", type=int, default=1000)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    args = p.parse_args()

    print("""
+--------------------------------------------------+
|   Hands LoRA - RTX 3060 6GB                      |
|   Dataset : hands (default 1000 images)          |
|   Rank    : 8                                    |
|   Steps   : 3000                                 |
+--------------------------------------------------+
    """)

    hands_dir = PROJECT_ROOT / "data" / "hands"
    if not args.skip_download:
        existing = list(hands_dir.glob("hand_*.jpg")) if hands_dir.is_dir() else []
        if len(existing) >= args.max_images * 0.9:
            print(f"Dataset already exists ({len(existing)} images) - skipping download")
        else:
            print("Step 1: Downloading hand images...")
            dl = PROJECT_ROOT / "scripts" / "download_hands_dataset.py"
            if not dl.is_file():
                print(f"Missing {dl.name}; add the downloader or use --skip_download.", file=sys.stderr)
                sys.exit(1)
            result = subprocess.call(
                [
                    sys.executable,
                    str(dl),
                    "--max-images",
                    str(args.max_images),
                    "--out-dir",
                    "data/hands",
                ],
                cwd=str(PROJECT_ROOT),
            )
            if result != 0:
                print("Download failed.")
                sys.exit(1)

    print("\nStep 2: Training hands LoRA...")
    cmd = [
        sys.executable,
        "training/train_lora.py",
        "--data_dir",
        "data/hands",
        "--output_dir",
        "outputs/hands_lora",
        "--prompt",
        "a photorealistic human hand with clean non-deformed fingers",
        "--sample_prompt",
        "a photorealistic human hand with five clean fingers, natural skin, sharp focus",
        "--steps",
        str(args.steps),
        "--rank",
        str(args.rank),
        "--lr",
        str(args.lr),
        "--batch_size",
        "1",
        "--resolution",
        "512",
        "--save_steps",
        "400",
        "--flip_prob",
        "0.0",
    ]

    result = subprocess.call(cmd, cwd=str(PROJECT_ROOT))

    if result == 0:
        print("""
+--------------------------------------------------+
|  Training complete!                              |
|  Checkpoint: outputs/hands_lora/                |
+--------------------------------------------------+
        """)
    else:
        print("Training failed.")


if __name__ == "__main__":
    main()
