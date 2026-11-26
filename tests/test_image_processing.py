import io
from PIL import Image
import pytest
from src.preprocessing import decode_image, image_tensor

def test_valid_image_tensor():
    buf = io.BytesIO()
    Image.new('RGB', (50, 50), (200, 20, 40)).save(buf, format='PNG')
    arr = image_tensor(buf.getvalue())
    assert arr.shape == (1, 224, 224, 3)
    assert arr.dtype.name == 'float32'

def test_bad_content_rejected():
    with pytest.raises(ValueError):
        decode_image(b'not an image')

def test_excessive_size_rejected():
    with pytest.raises(ValueError):
        decode_image(b'x' * (8*1024*1024+1))
