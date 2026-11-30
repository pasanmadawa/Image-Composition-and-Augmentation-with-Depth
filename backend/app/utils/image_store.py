import uuid
from pathlib import Path

from PIL import Image

from app.core.config import get_settings


class ImageStore:
    def __init__(self) -> None:
        self.base_dir = get_settings().workspace_dir
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def save(self, image: Image.Image, suffix: str = ".png") -> str:
        image_id = f"{uuid.uuid4().hex}{suffix}"
        image.save(self.base_dir / image_id)
        return image_id

    def path(self, image_id: str) -> Path:
        return self.base_dir / image_id

    def load(self, image_id: str) -> Image.Image:
        return Image.open(self.path(image_id)).convert("RGBA")


image_store = ImageStore()
