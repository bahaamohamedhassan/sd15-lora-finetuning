"""
download_celeba_dataset.py
---------------------------
Downloads CelebA-HQ celebrity faces to combine with existing FFHQ data.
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
    "photorealistic celebrity portrait, sharp facial features, professional lighting, high detail",
    "high quality celebrity headshot, natural skin texture, detailed face, studio lighting",
    "professional celebrity portrait, realistic features, sharp focus, natural lighting",
    "celebrity face photograph, detailed skin, realistic eyes, professional quality",
    "photorealistic celebrity close-up, sharp features, natural expression, soft lighting",
]

def main():
    out_dir = Path("data/faces")
    out_dir.mkdir(parents=True, exist_ok=True)

    existing_ffhq  = len(list(out_dir.glob("ffhq_*.jpg")))
    existing_celeb = len(list(out_dir.glob("celeb_*.jpg")))
    print(f"Existing: {existing_ffhq} FFHQ + {existing_celeb} CelebA images")

    if existing_celeb >= 30_000:
        print("CelebA-HQ already fully downloaded. Nothing to do.")
        return

    print(f"Resuming CelebA-HQ download from image {existing_celeb + 1} of 30,000 …")
    print("Loading dataset (streaming) …")

    dataset = load_dataset("huggan/CelebA-HQ", split="train", streaming=True)

    downloaded = 0
    skipped    = 0

    for i, row in enumerate(dataset):
        # Skip images already downloaded on a previous run
        if i < existing_celeb:
            continue

        try:
            image = row.get("image")
            if image is None:
                skipped += 1
                continue

            if not isinstance(image, Image.Image):
                image = Image.fromarray(image).convert("RGB")
            else:
                image = image.convert("RGB")

            image = image.resize((512, 512), Image.LANCZOS)

            # Always name celeb files from 1, independent of FFHQ count
            idx = existing_celeb + downloaded + 1
            img_path = out_dir / f"celeb_{idx:05d}.jpg"
            txt_path = out_dir / f"celeb_{idx:05d}.txt"

            image.save(img_path, "JPEG", quality=95)
            caption = CELEB_CAPTIONS[downloaded % len(CELEB_CAPTIONS)]
            txt_path.write_text(caption, encoding="utf-8")

            downloaded += 1

            if downloaded % 500 == 0:
                total = existing_ffhq + existing_celeb + downloaded
                print(f"  {downloaded:,} CelebA saved  (dataset total: {total:,})")

        except Exception:
            skipped += 1
            continue

    total = existing_ffhq + existing_celeb + downloaded
    print(f"\nDone: {downloaded:,} CelebA images added  |  skipped: {skipped}")
    print(f"Total dataset: {total:,} images (FFHQ + CelebA)")

if __name__ == "__main__":
    main()
