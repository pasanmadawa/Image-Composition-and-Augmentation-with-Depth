from io import BytesIO

from fastapi import UploadFile
from PIL import Image


async def read_upload_image(upload: UploadFile) -> Image.Image:
    payload = await upload.read()
    return Image.open(BytesIO(payload)).convert("RGBA")
