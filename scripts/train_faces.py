"""
Launch face portrait LoRA training on FFHQ dataset.
Prerequisite: python scripts/download_faces_dataset.py

Run: python train_faces.py
"""

import os
import subprocess
import sys
from pathlib import Path

DATA_DIR = Path("data/faces")
OUTPUT_DIR = Path("outputs/faces_lora")


def main():
    if not DATA_DIR.exists() or not list(DATA_DIR.glob("*.jpg")):
        print(f"No images found in {DATA_DIR}")
        print("Run: python scripts/download_faces_dataset.py")
        sys.exit(1)

    image_count = len(list(DATA_DIR.glob("*.jpg")))
    print(f"Found {image_count} training images")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("""
+--------------------------------------------------+
|   Face Portrait LoRA Training                    |
|   Dataset : FFHQ faces                            |
|   Rank    : 16  |  Steps: 7000                   |
+--------------------------------------------------+
    """)

    cmd = [
        sys.executable, "training/train_lora.py",
        "--data_dir", "data/faces",
        "--output_dir", "outputs/faces_lora",
        "--prompt", "a photorealistic portrait with sharp facial features",
        "--sample_prompt", "photorealistic portrait of a person, sharp focus, detailed face, natural lighting",
        "--steps", "7000",
        "--rank", "16",
        "--lr", "1e-4",
        "--save_steps", "700",
        "--flip_prob", "0.5",
    ]

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    result = subprocess.run(cmd, env=env)
    if result.returncode != 0:
        print(f"\nTraining failed (exit code {result.returncode})")
        sys.exit(result.returncode)

    print(f"\nDone. Check {OUTPUT_DIR} for saved checkpoints.")


if __name__ == "__main__":
    main()
