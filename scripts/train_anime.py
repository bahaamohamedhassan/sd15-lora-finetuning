"""
train_anime.py
---------------
LoRA training for anime art style.
"""

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main():
    print("""
+--------------------------------------------------+
|   Anime Style LoRA Training                      |
|   Dataset : streaming anime dataset              |
|   Rank    : 16  |  Steps: 2000                   |
+--------------------------------------------------+
    """)

    if not Path("data/anime").is_dir() or len(list(Path("data/anime").glob("anime_*.jpg"))) < 80:
        print("Step 1: Downloading anime dataset...")
        result = subprocess.call([sys.executable, "scripts/download_anime_dataset.py"], cwd=str(PROJECT_ROOT))
        if result != 0:
            return
    else:
        print("Dataset exists - skipping download")

    print("\nStep 2: Training anime style LoRA...")
    cmd = [
        sys.executable, "training/train_lora.py",
        "--data_dir", "data/anime",
        "--output_dir", "outputs/anime_lora",
        "--prompt", "anime style illustration with vibrant colors",
        "--sample_prompt", "anime style portrait of a girl with blue hair, vibrant colors, cel shading",
        "--steps", "2000",
        "--rank", "16",
        "--lr", "1e-4",
        "--save_steps", "200",
        "--flip_prob", "0.5",
    ]

    subprocess.call(cmd, cwd=str(PROJECT_ROOT))

    print("""
+--------------------------------------------------+
|  Training complete!                              |
|  Test with: streamlit run app_sd_lora.py         |
+--------------------------------------------------+
    """)


if __name__ == "__main__":
    main()
