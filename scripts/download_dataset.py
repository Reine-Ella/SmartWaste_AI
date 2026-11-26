"""Download TrashNet and split genuine images into train/val/test.

Skips macOS ZIP resource-fork files (__MACOSX/._*) and hidden files.
Run: python -m scripts.download_dataset
"""
from collections import defaultdict
from pathlib import Path
import io
import random
import urllib.request
import zipfile

from PIL import Image, UnidentifiedImageError
from src.config import DATA, CLASSES

URL = "https://github.com/garythung/trashnet/raw/master/data/dataset-resized.zip"
SPLITS = ("train", "val", "test")


def download_and_split(seed=42):
    existing = [name for name in SPLITS if (DATA / name).exists()]
    if existing:
        raise SystemExit(
            "Existing data folders found: " + ", ".join(existing) + ".\n"
            "The previous attempt may have left PARTIAL data. Before retrying, "
            "remove only data/train, data/val, and data/test after checking "
            "they contain no data you need to keep."
        )

    print("Downloading TrashNet dataset (~41 MB). Internet required...")
    request = urllib.request.Request(URL, headers={"User-Agent": "SmartWasteAI/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            content = response.read()
        archive = zipfile.ZipFile(io.BytesIO(content))
    except Exception as exc:
        raise SystemExit(f"Download failed: {exc}\nSource: https://github.com/garythung/trashnet") from exc

    files = defaultdict(list)
    skipped_metadata = 0
    for info in archive.infolist():
        parts = Path(info.filename).parts
        # ZIPs created on macOS include entries which LOOK like JPGs but are
        # actually AppleDouble metadata rather than real image files.
        if (info.is_dir() or
            "__MACOSX" in parts or
            any(p.startswith(".") for p in parts) or
            Path(info.filename).suffix.lower() not in (".jpg", ".jpeg", ".png")):
            skipped_metadata += 1
            continue
        label = next((part for part in parts if part in CLASSES), None)
        if label is not None:
            files[label].append(info)

    print(f"Ignored {skipped_metadata} directories / metadata / non-image entries")
    for label in CLASSES:
        if len(files[label]) < 20:
            raise SystemExit(f"Missing genuine images for {label}: found {len(files[label])}")

    # Read/validate all images before creating output folders, so invalid
    # entries do not get silently added to the training data.
    for label in CLASSES:
        for info in files[label]:
            try:
                with archive.open(info) as entry:
                    with Image.open(entry) as im:
                        im.verify()
            except (OSError, ValueError, UnidentifiedImageError) as exc:
                raise SystemExit(f"Invalid dataset image {info.filename}: {exc}") from exc

    rng = random.Random(seed)
    for label in CLASSES:
        images = sorted(files[label], key=lambda i: i.filename)
        rng.shuffle(images)
        count = len(images)
        n_train, n_val = int(count * 0.70), int(count * 0.15)
        assignments = (["train"] * n_train + ["val"] * n_val +
                       ["test"] * (count - n_train - n_val))
        for index, (info, split) in enumerate(zip(images, assignments)):
            target = DATA / split / label / f"{label}_{index:04d}.jpg"
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as entry:
                with Image.open(entry) as im:
                    im.convert("RGB").save(target, format="JPEG", quality=93)
        print(f"{label:12}: {count} images -> train {n_train}, val {n_val}, test {count - n_train - n_val}")

    print("Dataset ready at data/{train,val,test}. Keep the test set isolated from retraining.")


if __name__ == "__main__":
    download_and_split()
