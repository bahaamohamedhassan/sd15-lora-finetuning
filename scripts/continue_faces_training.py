"""
continue_faces_training.py
---------------------------
Continue training the existing face LoRA with CelebA-HQ data.

Steps:
  1. Download CelebA-HQ (if not already done)
  2. Resume from the latest faces_lora checkpoint into a new combined output dir
"""

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main():
    print("""
+--------------------------------------------------+
|   Continue Face LoRA Training                    |
|   Adding CelebA-HQ to existing FFHQ LoRA        |
+--------------------------------------------------+
    """)

    faces_dir = PROJECT_ROOT / "data" / "faces"
    ffhq_count  = len(list(faces_dir.glob("ffhq_*.jpg")))
    celeb_count = len(list(faces_dir.glob("celeb_*.jpg")))
    total       = ffhq_count + celeb_count
    print(f"Current dataset: {ffhq_count:,} FFHQ + {celeb_count:,} CelebA = {total:,} total")

    # ── Step 1: Download CelebA if needed ─────────────────────────────────────
    if celeb_count < 20_000:
        print("\nStep 1: Downloading CelebA-HQ …")
        result = subprocess.call(
            [sys.executable, "scripts/download_celeba_dataset.py"],
            cwd=str(PROJECT_ROOT),
        )
        if result != 0:
            print("Download failed — aborting.")
            return
    else:
        print(f"Step 1: CelebA already present ({celeb_count:,} images) — skipping download.")

    # ── Step 2: Find latest checkpoint to resume from ─────────────────────────
    lora_dir = PROJECT_ROOT / "outputs" / "faces_lora"
    latest_ckpt = None
    if lora_dir.exists():
        checkpoints = sorted(lora_dir.glob("lora_step_*.safetensors"))
        if checkpoints:
            latest_ckpt = checkpoints[-1]
            print(f"\nStep 2: Resuming from {latest_ckpt.name} …")
        else:
            print("\nStep 2: No checkpoint found — training from scratch.")
    else:
        print("\nStep 2: No checkpoint found — training from scratch.")

    # ── Step 3: Launch training ────────────────────────────────────────────────
    cmd = [
        sys.executable, "training/train_lora.py",
        "--data_dir",      "data/faces",
        "--output_dir",    "outputs/faces_lora_combined",
        "--prompt",        "photorealistic portrait with sharp facial features",
        "--sample_prompt", "photorealistic celebrity portrait, detailed face, natural lighting",
        "--steps",         "5000",
        "--rank",          "16",
        "--lr",            "5e-5",   # lower LR for continued fine-tuning
        "--save_steps",    "500",
        "--flip_prob",     "0.5",
    ]

    if latest_ckpt:
        cmd += ["--resume_from", str(latest_ckpt)]

    print("\nStep 3: Starting training …")
    subprocess.call(cmd, cwd=str(PROJECT_ROOT))

    print("""
+--------------------------------------------------+
|  Training complete!                              |
|  Combined LoRA: outputs/faces_lora_combined/    |
+--------------------------------------------------+
    """)


if __name__ == "__main__":
    main()
