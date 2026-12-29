import random
import shutil
from pathlib import Path

source = Path.home() / "Music/Ambulance.v20-final_dataset.yolov8"
destination = Path("ambulance_dataset")

images = list((source / "train/images").glob("*.jpg"))

random.seed(42)
random.shuffle(images)

total = len(images)
train_end = int(total * 0.8)
val_end = int(total * 0.9)

splits = {
    "train": images[:train_end],
    "valid": images[train_end:val_end],
    "test": images[val_end:]
}

for split, files in splits.items():
    image_dir = destination / split / "images"
    label_dir = destination / split / "labels"

    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    for image in files:
        label = source / "train/labels" / (image.stem + ".txt")

        if label.exists():
            image_link = image_dir / image.name
            label_link = label_dir / label.name

            if image_link.exists() and not image_link.is_symlink():
                image_link.unlink()

            if label_link.exists() and not label_link.is_symlink():
                label_link.unlink()

            if not image_link.exists():
                image_link.symlink_to(image.resolve())

            if not label_link.exists():
                label_link.symlink_to(label.resolve())

    print(f"{split}: {len(files)} images")

shutil.copy2(source / "data.yaml", destination / "data.yaml")

print("Dataset preparation completed!")
