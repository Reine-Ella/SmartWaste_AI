"""Split manually downloaded TrashNet folder into fixed train/val/test directories."""
import argparse
import random
from pathlib import Path
from PIL import Image
from src.config import DATA, CLASSES

def split(source):
    source = Path(source)
    if not all((source / cls).is_dir() for cls in CLASSES):
        raise SystemExit('Source must directly contain 6 class subfolders: ' + ', '.join(CLASSES))
    if any((DATA / part).exists() for part in ('train','val','test')):
        raise SystemExit('Dataset split already exists; refusing to overwrite it.')
    rng = random.Random(42)
    for label in CLASSES:
        files = sorted(f for f in (source / label).iterdir() if f.suffix.lower() in ('.jpg','.jpeg','.png'))
        if len(files) < 20: raise SystemExit(f'Not enough images in {label}')
        rng.shuffle(files)
        n = len(files)
        splits = ['train']*int(.7*n) + ['val']*int(.15*n)
        splits += ['test']*(n-len(splits))
        for i, (file, split_name) in enumerate(zip(files,splits)):
            output = DATA / split_name / label / f'{label}_{i:04d}.jpg'
            output.parent.mkdir(parents=True,exist_ok=True)
            with Image.open(file) as im:
                im.convert('RGB').save(output, quality=93)
        print(label, n)
    print('Ready.')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source',required=True)
    split(parser.parse_args().source)
