"""Consistent image handling for training, API and validation."""
from PIL import Image, ImageOps, UnidentifiedImageError
import io
import numpy as np
from src.config import IMAGE_SIZE

MAX_BYTES = 8 * 1024 * 1024

def decode_image(data: bytes):
    if not data or len(data) > MAX_BYTES:
        raise ValueError('Image must be nonempty and smaller than 8 MB')
    try:
        with Image.open(io.BytesIO(data)) as img:
            img.verify()
        with Image.open(io.BytesIO(data)) as img:
            img = ImageOps.exif_transpose(img).convert('RGB')
            if img.width < 16 or img.height < 16:
                raise ValueError('Image dimensions must be at least 16 x 16')
            return img.copy()
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError('Unsupported or corrupt image') from exc

def image_tensor(data: bytes):
    image = decode_image(data).resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    return np.expand_dims(np.asarray(image, dtype='float32'), axis=0)
