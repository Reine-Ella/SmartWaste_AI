# Manual dataset alternative

Official archive: https://github.com/garythung/trashnet/blob/master/data/dataset-resized.zip

If the script cannot download the archive, download `dataset-resized.zip` yourself from the link above. Unzip it. Ensure it contains six folders named `cardboard`, `glass`, `metal`, `paper`, `plastic`, `trash` (sometimes nested under `dataset-resized`).

Use `python -m scripts.split_local_dataset --source "C:\path\to\dataset-resized"` to create `data/train`, `data/val`, `data/test` using the same seeded split. Run once. The script refuses to overwrite an existing test set.
