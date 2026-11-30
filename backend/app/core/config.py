from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel


class Settings(BaseModel):
    workspace_dir: Path = Path("workspace")
    max_upload_size_mb: int = 25
    device: str = "cpu"
    mask2former_model: str = "facebook/mask2former-swin-base-coco-panoptic"
    dpt_model: str = "Intel/dpt-large"


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.workspace_dir.mkdir(parents=True, exist_ok=True)
    return settings
