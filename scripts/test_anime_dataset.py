from datasets import load_dataset
from PIL import Image

print("Testing dataset: Dhiraj45/AnimeStyle")
dataset = load_dataset("Dhiraj45/AnimeStyle", split="train", streaming=True)

print("\nChecking first 5 images...")
for i, row in enumerate(dataset):
    if i >= 5:
        break

    print(f"\nRow {i+1}:")
    print(f"  Keys: {row.keys()}")

    image = row.get("Image") or row.get("image") or row.get("img")
    if image:
        if not isinstance(image, Image.Image):
            image = Image.fromarray(image).convert("RGB")
        print(f"  Image size: {image.size}")
        image.save(f"test_anime_{i+1}.jpg")
        print(f"  Saved: test_anime_{i+1}.jpg")
    else:
        print(f"  No image found!")

print("\n✅ Check the saved images to see if they're good quality anime art")
