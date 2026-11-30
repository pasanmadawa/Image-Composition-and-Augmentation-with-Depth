from typing import Literal

from pydantic import BaseModel, Field


class Point(BaseModel):
    x: float
    y: float


class ForegroundSelectionRequest(BaseModel):
    image_id: str
    polygon: list[Point] = Field(min_length=3)
    extraction_mode: Literal["polygon", "rembg"] = "rembg"


class BackgroundAnalysisResponse(BaseModel):
    image_id: str
    segmentation_image_id: str
    depth_image_id: str
    segmentation_url: str
    depth_url: str
    objects: list[dict]


class PlacementRequest(BaseModel):
    foreground_image_id: str
    background_image_id: str
    x: int
    y: int
    scale: float = Field(gt=0.05, le=5.0)
    depth_bias: float = 0.0
    occlusion_object_ids: list[int] = Field(default_factory=list)
    placement_mode: Literal["behind", "front", "inside"] = "front"
    target_object_id: int | None = None
    target_object_bbox: list[int] | None = Field(default=None, min_length=4, max_length=4)
    target_object_color: list[int] | None = Field(default=None, min_length=3, max_length=3)


class CompositionRequest(BaseModel):
    foreground_image_id: str
    background_image_id: str
    segmentation_image_id: str | None = None
    depth_image_id: str | None = None
    placement: PlacementRequest
    harmonize: bool = True
    shadow: bool = False
    diffusion_strength: float = Field(default=0.35, ge=0.0, le=1.0)
    mode: Literal["draft", "refine"] = "draft"


class UploadResponse(BaseModel):
    image_id: str
    url: str
    width: int
    height: int
