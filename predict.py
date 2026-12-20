"""Classify images as cat or dog with a trained model.

    python predict.py photo.jpg
    python predict.py cats_and_dogs_datasets/test --csv predictions.csv
"""
import argparse
import csv
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

IMAGE_SIZE = (224, 224)
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}
DEFAULT_MODEL = Path(__file__).parent / "my_models" / "mobilenetv2.keras"


def find_images(paths):
    images = []
    for path in paths:
        if path.is_dir():
            images += sorted(p for p in path.rglob("*") if p.suffix.lower() in EXTENSIONS)
        elif path.is_file():
            images.append(path)
        else:
            sys.exit(f"error: no such file or folder: {path}")
    return images


def load_image(path):
    """Decode and resize the same way image_dataset_from_directory does in training."""
    import tensorflow as tf

    image = tf.io.decode_image(tf.io.read_file(str(path)), channels=3, expand_animations=False)
    return tf.image.resize(image, IMAGE_SIZE).numpy()


def main():
    parser = argparse.ArgumentParser(description="Classify images as cat or dog.")
    parser.add_argument("paths", nargs="+", type=Path, help="image files or folders")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="path to a .keras model")
    parser.add_argument("--csv", type=Path, help="also write the predictions to this CSV file")
    args = parser.parse_args()

    if not args.model.is_file():
        sys.exit(f"error: model not found: {args.model} (run experiment.ipynb to train it)")
    paths = find_images(args.paths)
    if not paths:
        sys.exit("error: no images found")

    import numpy as np
    import tensorflow as tf

    model = tf.keras.models.load_model(args.model)

    rows, failed = [], 0
    for start in range(0, len(paths), 32):
        batch = []
        for path in paths[start:start + 32]:
            try:
                batch.append((path, load_image(path)))
            except (tf.errors.OpError, ValueError):
                print(f"skipped (not a readable image): {path}", file=sys.stderr)
                failed += 1
        if not batch:
            continue
        # The model outputs P(dog): classes are numbered alphabetically, cats=0, dogs=1.
        scores = model.predict(np.stack([image for _, image in batch]), verbose=0)[:, 0]
        for (path, _), p_dog in zip(batch, scores):
            label = "dog" if p_dog >= 0.5 else "cat"
            confidence = float(max(p_dog, 1 - p_dog))
            rows.append((str(path), label, f"{confidence:.4f}"))
            print(f"{path}: {label} ({confidence:.1%})")

    if args.csv:
        with args.csv.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["file", "label", "confidence"])
            writer.writerows(rows)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
