"""
download_celeba_only.py
------------------------
Downloads CelebA-HQ to a separate data/celeba directory.
Supports resuming — safe to re-run if interrupted.
"""

from pathlib import Path
import sys

try:
    from datasets import load_dataset
    from PIL import Image
except ImportError:
    print("Run: pip install datasets pillow")
    sys.exit(1)

CELEB_CAPTIONS = [
    "photorealistic celebrity portrait, sharp facial features, professional lighting",
    "celebrity headshot, natural skin texture, detailed face, studio quality",
    "professional celebrity photograph, realistic features, sharp focus",
    "celebrity face close-up, detailed skin, realistic eyes, high quality",
]


def main():
    out_dir = Path("data/celeba")
    out_dir.mkdir(parents=True, exist_ok=True)

    existing = len(list(out_dir.glob("celeb_*.jpg")))
    if existing > 0:
        print(f"Resuming download — {existing:,} images already saved, continuing from {existing + 1} …")
    else:
        print("Loading CelebA-HQ dataset (30,000 celebrity faces) …")

    dataset = load_dataset("irodkin/celeba_with_llava_shorter_captions", split="train", streaming=True)

    downloaded = 0
    skipped    = 0

    for i, row in enumerate(dataset):
        # Skip images already saved from a previous run
        if i < existing:
            continue

        try:
            image   = row.get("image") or row.get("img")
            caption = row.get("caption") or row.get("text")

            if image is None:
                skipped += 1
                continue

            if not isinstance(image, Image.Image):
                image = Image.fromarray(image).convert("RGB")
            else:
                image = image.convert("RGB")

            image = image.resize((512, 512), Image.LANCZOS)

            idx      = existing + downloaded + 1
            img_path = out_dir / f"celeb_{idx:05d}.jpg"
            txt_path = out_dir / f"celeb_{idx:05d}.txt"

            image.save(img_path, "JPEG", quality=95)
            if caption and caption.strip():
                txt_path.write_text(caption.strip(), encoding="utf-8")
            else:
                txt_path.write_text(CELEB_CAPTIONS[downloaded % len(CELEB_CAPTIONS)], encoding="utf-8")

            downloaded += 1
            if downloaded % 1_000 == 0:
                print(f"  {existing + downloaded:,} images saved …")

        except Exception:
            skipped += 1
            continue

    print(f"\nDone: {downloaded:,} new images saved  |  skipped: {skipped}")
    print(f"Total in {out_dir}: {existing + downloaded:,} images")


if __name__ == "__main__":
    main()
