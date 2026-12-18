"""
Download FFHQ face dataset from HuggingFace for face portrait LoRA training.
Saves 512x512 JPEG images + caption .txt files to data/faces/.

Run: python scripts/download_faces_dataset.py
"""

from pathlib import Path
from PIL import Image
from datasets import load_dataset

FACE_CAPTIONS = [
    "a photorealistic portrait of a person, sharp facial features, natural lighting",
    "photorealistic face portrait, detailed skin texture, soft studio lighting",
    "a high quality portrait photo, sharp focus, realistic facial features",
    "photorealistic human face, natural expression, detailed eyes and skin",
    "portrait photography, realistic face, professional lighting, sharp details",
    "a person's face, photorealistic, natural skin tones, detailed features",
    "high resolution face portrait, realistic rendering, soft natural light",
    "photorealistic close-up portrait, detailed facial features, bokeh background",
]


def main():
    out_dir = Path("data/faces")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Check how many images already exist
    existing = sorted(out_dir.glob("ffhq_*.jpg"))
    start_from = len(existing)

    if start_from > 0:
        print(f"Found {start_from} existing images - resuming download...")

    print("Loading FFHQ full dataset (70,000 images) from HuggingFace...")
    print("This will take 3-4 hours to download...")

    dataset = load_dataset("marcosv/ffhq-dataset", split="train", streaming=True)

    saved = start_from
    skipped = 0
    processed = 0

    for row in dataset:
        # Skip already downloaded images
        if processed < start_from:
            processed += 1
            continue

        try:
            image = row.get("image")

            if image is None:
                skipped += 1
                processed += 1
                continue

            if not isinstance(image, Image.Image):
                image = Image.fromarray(image).convert("RGB")
            else:
                image = image.convert("RGB")

            image = image.resize((512, 512), Image.LANCZOS)

            img_path = out_dir / f"ffhq_{saved+1:05d}.jpg"
            txt_path = out_dir / f"ffhq_{saved+1:05d}.txt"

            image.save(img_path, "JPEG", quality=95)
            caption = FACE_CAPTIONS[saved % len(FACE_CAPTIONS)]
            txt_path.write_text(caption, encoding="utf-8")

            saved += 1
            processed += 1

            if saved % 500 == 0:
                print(f"  Downloaded {saved} images... (skipped {skipped})")

        except Exception as e:
            skipped += 1
            processed += 1
            continue

    print(f"\nDone: {saved} FFHQ images saved to {out_dir}")
    print(f"Skipped: {skipped}")


if __name__ == "__main__":
    main()
