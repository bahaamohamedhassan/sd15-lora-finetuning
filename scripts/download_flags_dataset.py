"""
download_flags_dataset.py
--------------------------
Downloads world flag images for LoRA training.
"""

from pathlib import Path
import sys

try:
    from datasets import load_dataset
    from PIL import Image
except ImportError:
    print("Run: pip install datasets pillow")
    sys.exit(1)


def main():
    out_dir = Path("data/flags")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading flags dataset from HuggingFace...")
    dataset = load_dataset("Aniket96/country-flags-dataset", split="train", streaming=True)

    saved = 0
    target = 200

    for row in dataset:
        if saved >= target:
            break

        try:
            image = row.get("image")
            label = row.get("label") or row.get("country") or f"country_{saved}"

            if not isinstance(image, Image.Image):
                image = Image.fromarray(image).convert("RGB")
            else:
                image = image.convert("RGB")

            image = image.resize((512, 512), Image.LANCZOS)

            img_path = out_dir / f"flag_{saved+1:03d}.jpg"
            txt_path = out_dir / f"flag_{saved+1:03d}.txt"

            image.save(img_path, "JPEG", quality=95)
            caption = f"flag of {label}, national flag, clean design, sharp details"
            txt_path.write_text(caption, encoding="utf-8")

            saved += 1
            if saved % 20 == 0:
                print(f"  [{saved}/{target}] saved")

        except Exception:
            continue

    print(f"\nDone: {saved} flags saved to {out_dir}")


if __name__ == "__main__":
    main()
