"""
train_flags.py
---------------
LoRA training for world flags.
"""

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent


def main():
    print("""
+--------------------------------------------------+
|   Flags LoRA Training                            |
|   Dataset : 200 country flags                    |
|   Rank    : 8  |  Steps: 1500                    |
+--------------------------------------------------+
    """)

    if not Path("data/flags").is_dir() or len(list(Path("data/flags").glob("flag_*.jpg"))) < 150:
        print("Step 1: Downloading flags...")
        result = subprocess.call([sys.executable, "scripts/download_flags_dataset.py"], cwd=str(PROJECT_ROOT))
        if result != 0:
            return
    else:
        print("Dataset exists - skipping download")

    print("\nStep 2: Training...")
    cmd = [
        sys.executable, "training/train_lora.py",
        "--data_dir", "data/flags",
        "--output_dir", "outputs/flags_lora",
        "--prompt", "a national flag with clean design",
        "--sample_prompt", "flag of Egypt, national flag, clean design",
        "--steps", "1500",
        "--rank", "8",
        "--lr", "1e-4",
        "--save_steps", "300",
        "--flip_prob", "0.0",
    ]

    subprocess.call(cmd, cwd=str(PROJECT_ROOT))


if __name__ == "__main__":
    main()
