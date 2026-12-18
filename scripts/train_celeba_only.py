"""
train_celeba_only.py
---------------------
Train a LoRA on CelebA-HQ (30K celebrity faces), then merge it with
the existing FFHQ LoRA to produce a single combined face LoRA.

Merge strategy: weighted average of the two LoRA weight tensors.
  merged = ffhq_weight * W_ffhq + celeba_weight * W_celeba
Both weights default to 0.5 (equal blend), adjustable below.
"""

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

FFHQ_MERGE_WEIGHT   = 0.5   # contribution from the FFHQ LoRA
CELEBA_MERGE_WEIGHT = 0.5   # contribution from the CelebA LoRA


def merge_loras(ffhq_path: Path, celeba_path: Path, out_path: Path) -> None:
    from safetensors.torch import load_file, save_file

    print(f"\n[merge] Loading FFHQ   LoRA: {ffhq_path.name}")
    state_ffhq = load_file(str(ffhq_path))
    print(f"[merge] Loading CelebA LoRA: {celeba_path.name}")
    state_celeb = load_file(str(celeba_path))

    merged = {}
    all_keys = set(state_ffhq) | set(state_celeb)
    for key in sorted(all_keys):
        if key in state_ffhq and key in state_celeb:
            merged[key] = (
                FFHQ_MERGE_WEIGHT   * state_ffhq[key].float()
                + CELEBA_MERGE_WEIGHT * state_celeb[key].float()
            ).half()
        elif key in state_ffhq:
            merged[key] = state_ffhq[key]
        else:
            merged[key] = state_celeb[key]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(merged, str(out_path))
    print(f"[merge] Saved merged LoRA → {out_path}  ({len(merged)} tensors)")


def find_latest(lora_dir: Path) -> Path | None:
    if not lora_dir.exists():
        return None
    ckpts = sorted(lora_dir.glob("lora_step_*.safetensors"))
    return ckpts[-1] if ckpts else None


def main():
    print("""
+--------------------------------------------------+
|   CelebA LoRA Training (30K celebrity faces)     |
|   Will merge with FFHQ LoRA after training       |
+--------------------------------------------------+
    """)

    celeba_dir = PROJECT_ROOT / "data" / "celeba"

    # ── Step 1: Download CelebA if needed ─────────────────────────────────────
    celeba_count = len(list(celeba_dir.glob("celeb_*.jpg"))) if celeba_dir.exists() else 0
    if celeba_count < 20_000:
        print("Step 1: Downloading CelebA-HQ …")
        result = subprocess.call(
            [sys.executable, "scripts/download_celeba_only.py"],
            cwd=str(PROJECT_ROOT),
        )
        if result != 0:
            print("Download failed — aborting.")
            return
    else:
        print(f"Step 1: CelebA dataset exists ({celeba_count:,} images) — skipping download.")

    # ── Step 2: Train CelebA LoRA ──────────────────────────────────────────────
    print("\nStep 2: Training CelebA LoRA …")
    cmd = [
        sys.executable, "training/train_lora.py",
        "--data_dir",      "data/celeba",
        "--output_dir",    "outputs/celeba_lora",
        "--prompt",        "photorealistic celebrity portrait with sharp features",
        "--sample_prompt", "celebrity face photograph, detailed features, professional lighting",
        "--steps",         "5000",
        "--rank",          "16",
        "--lr",            "1e-4",
        "--save_steps",    "500",
        "--flip_prob",     "0.5",
    ]
    result = subprocess.call(cmd, cwd=str(PROJECT_ROOT))
    if result != 0:
        print("Training failed — skipping merge.")
        return

    # ── Step 3: Merge FFHQ + CelebA LoRAs ─────────────────────────────────────
    print("\nStep 3: Merging with FFHQ LoRA …")

    ffhq_ckpt   = find_latest(PROJECT_ROOT / "outputs" / "faces_lora")
    celeba_ckpt = find_latest(PROJECT_ROOT / "outputs" / "celeba_lora")

    if ffhq_ckpt is None:
        print("  No FFHQ checkpoint found — skipping merge.")
        print("  Run train_faces.py first to produce a faces_lora checkpoint.")
    elif celeba_ckpt is None:
        print("  No CelebA checkpoint found — something went wrong during training.")
    else:
        merged_path = PROJECT_ROOT / "outputs" / "faces_merged_lora" / "lora_merged.safetensors"
        merge_loras(ffhq_ckpt, celeba_ckpt, merged_path)

        print(f"""
+--------------------------------------------------+
|  All done!                                       |
|                                                  |
|  FFHQ   LoRA : {str(ffhq_ckpt.name):<33}|
|  CelebA LoRA : {str(celeba_ckpt.name):<33}|
|  Merged LoRA : outputs/faces_merged_lora/        |
|                                                  |
|  Load the merged LoRA in app_sd_lora.py under   |
|  the "Faces" or a new "Merged" entry.           |
+--------------------------------------------------+
        """)


if __name__ == "__main__":
    main()
