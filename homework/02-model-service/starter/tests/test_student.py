from io import BytesIO

import pytest
from model import CaptionInput
from PIL import Image
from pydantic import ValidationError


def test_accepts_png_at_pixel_limit():
    out = BytesIO()
    Image.new("RGB", (1024, 1024)).save(out, format="PNG")
    image = out.getvalue()

    assert CaptionInput(image=image).image == image


def test_rejects_png_with_bad_checksum():
    out = BytesIO()
    Image.new("RGB", (1, 1)).save(out, format="PNG")
    image = bytearray(out.getvalue())
    chunk = image.index(b"IDAT")
    length = int.from_bytes(image[chunk - 4 : chunk], "big")
    image[chunk + 4 + length] ^= 1

    with pytest.raises(ValidationError, match="Invalid image bytes"):
        CaptionInput(image=bytes(image))
