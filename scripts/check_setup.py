from importlib import metadata

from src.config import DATA, MODEL_PATH, CLASSES

packages = {
    "tensorflow": "tensorflow",
    "fastapi": "fastapi",
    "streamlit": "streamlit",
    "sklearn": "scikit-learn",
    "PIL": "Pillow",
    "locust": "locust",
    "nbformat": "nbformat",
}

missing = []
for import_name, distribution in packages.items():
    try:
        version = metadata.version(distribution)
        print(f"[OK] {import_name}: {version}")
    except metadata.PackageNotFoundError:
        missing.append(distribution)
        print(f"[MISSING] {import_name}: not installed")

print("Classes:", ", ".join(CLASSES))
for folder in ("train", "val", "test"):
    path = DATA / folder
    print(f"Dataset {folder}:", "ready" if path.exists() else "not downloaded")
print("Model:", "ready" if MODEL_PATH.exists() else "not trained")

if missing:
    raise SystemExit("Missing dependencies: " + ", ".join(missing))
else:
    print("[OK] All required packages are installed")
