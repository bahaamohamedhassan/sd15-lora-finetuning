"""
download_anime_dataset.py
--------------------------
Downloads anime-style images for LoRA training.
Uses a curated anime art dataset from HuggingFace.
"""

from pathlib import Path
import sys

try:
    from datasets import load_dataset
    from PIL import Image
except ImportError:
    print("Run: pip install datasets pillow")
    sys.exit(1)

ANIME_CAPTIONS = [
    "anime style illustration, vibrant colors, cel shading, clean linework",
    "anime art style, colorful, sharp outlines, digital painting",
    "Japanese anime style, bright colors, smooth shading, detailed",
    "anime illustration style, bold colors, clean lines, expressive",
    "anime artwork, vivid colors, cel-shaded, high quality",
]


def main():
    out_dir = Path("data/anime")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading anime dataset from HuggingFace...")
    dataset = load_dataset("Dhiraj45/AnimeStyle", split="train", streaming=True)

    saved = 0
    target = 100  # 100 images is enough for anime style

    for row in dataset:
        if saved >= target:
            break

        try:
            # Try different possible field names
            image = row.get("Image") or row.get("image") or row.get("img")

            if image is None:
                continue

            if not isinstance(image, Image.Image):
                image = Image.fromarray(image).convert("RGB")
            else:
                image = image.convert("RGB")

            # Filter low quality
            if min(image.size) < 256:
                continue

            # Resize to 512x512
            image = image.resize((512, 512), Image.LANCZOS)

            img_path = out_dir / f"anime_{saved+1:03d}.jpg"
            txt_path = out_dir / f"anime_{saved+1:03d}.txt"

            image.save(img_path, "JPEG", quality=95)
            caption = ANIME_CAPTIONS[saved % len(ANIME_CAPTIONS)]
            txt_path.write_text(caption, encoding="utf-8")

            saved += 1
            if saved % 10 == 0:
                print(f"  [{saved}/{target}] saved")

        except Exception:
            continue

    print(f"\nDone: {saved} anime images saved to {out_dir}")


if __name__ == "__main__":
    main()
