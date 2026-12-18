"""
download_dataset.py
--------------------
Downloads LAION-Aesthetics v2 dataset for photorealism LoRA training.
Resumes from existing images if interrupted.
"""

from pathlib import Path
import sys
import argparse

try:
    from datasets import load_dataset
    from PIL import Image
except ImportError:
    print("Run: pip install datasets pillow")
    sys.exit(1)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-images", type=int, default=1000)
    parser.add_argument("--out-dir", default="data/photorealism")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    existing = sorted(out_dir.glob("img_*.jpg"))
    start_from = len(existing)

    if start_from > 0:
        print(f"Found {start_from} existing images - resuming download...")

    if start_from >= args.max_images:
        print(f"Already have {start_from} images (target: {args.max_images})")
        return

    print(f"Loading LAION-Aesthetics v2 dataset from HuggingFace...")
    print(f"Target: {args.max_images} images")

    dataset = load_dataset(
        "woweenie/laion-600k-aesthetic-6.5plus-768-32k",
        split="train",
        streaming=True,
    )

    saved     = start_from
    skipped   = 0
    processed = 0

    dataset_iter = iter(dataset)

    while saved < args.max_images:
        # Fetch the next row — catch corrupt images that fail inside the iterator
        try:
            row = next(dataset_iter)
        except StopIteration:
            break
        except Exception:
            skipped   += 1
            processed += 1
            continue

        if processed < start_from:
            processed += 1
            continue

        try:
            image   = row.get("image") or row.get("jpg")
            caption = row.get("caption") or row.get("TEXT") or ""

            if image is None:
                skipped += 1
                processed += 1
                continue

            if not isinstance(image, Image.Image):
                image = Image.fromarray(image).convert("RGB")
            else:
                image = image.convert("RGB")

            if min(image.size) < 256:
                skipped += 1
                processed += 1
                continue

            # Centre-crop to 512×512
            w, h  = image.size
            scale = 512 / min(w, h)
            image = image.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
            w, h  = image.size
            left  = (w - 512) // 2
            top   = (h - 512) // 2
            image = image.crop((left, top, left + 512, top + 512))

            img_path = out_dir / f"img_{saved + 1:04d}.jpg"
            txt_path = out_dir / f"img_{saved + 1:04d}.txt"

            image.save(img_path, "JPEG", quality=95)
            txt_path.write_text(
                caption.strip() if caption.strip() else "photorealistic image with high detail",
                encoding="utf-8",
            )

            saved     += 1
            processed += 1

            if saved % 100 == 0:
                print(f"  [{saved}/{args.max_images}] saved, {skipped} skipped")

        except Exception:
            skipped   += 1
            processed += 1
            continue

    print(f"\nDone: {saved} images saved to {out_dir}")
    print(f"Skipped: {skipped}")

if __name__ == "__main__":
    main()
