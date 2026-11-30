from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from app.schemas.pipeline import (
    BackgroundAnalysisResponse,
    CompositionRequest,
    ForegroundSelectionRequest,
    UploadResponse,
)
from app.services.background_service import background_service
from app.services.composition_service import composition_service
from app.services.foreground_service import foreground_service
from app.utils.files import read_upload_image
from app.utils.image_store import image_store


router = APIRouter()


@router.post("/upload", response_model=UploadResponse)
async def upload_image(file: UploadFile = File(...)) -> UploadResponse:
    image = await read_upload_image(file)
    image_id = image_store.save(image)
    return UploadResponse(
        image_id=image_id,
        url=f"/api/images/{image_id}",
        width=image.width,
        height=image.height,
    )


@router.post("/foreground/select", response_model=UploadResponse)
async def select_foreground(request: ForegroundSelectionRequest) -> UploadResponse:
    source = image_store.load(request.image_id)
    cutout, _ = foreground_service.extract_object(
        source,
        request.polygon,
        extraction_mode=request.extraction_mode,
    )
    image_id = image_store.save(cutout)
    return UploadResponse(
        image_id=image_id,
        url=f"/api/images/{image_id}",
        width=cutout.width,
        height=cutout.height,
    )


@router.post("/background/analyze", response_model=BackgroundAnalysisResponse)
async def analyze_background(file: UploadFile = File(...)) -> BackgroundAnalysisResponse:
    image = await read_upload_image(file)
    image_id = image_store.save(image)
    analysis = background_service.analyze(image)
    segmentation_id = image_store.save(analysis.segmentation_image.convert("RGBA"))
    depth_id = image_store.save(analysis.depth_image.convert("RGBA"))
    return BackgroundAnalysisResponse(
        image_id=image_id,
        segmentation_image_id=segmentation_id,
        depth_image_id=depth_id,
        segmentation_url=f"/api/images/{segmentation_id}",
        depth_url=f"/api/images/{depth_id}",
        objects=analysis.objects,
    )


@router.post("/compose", response_model=UploadResponse)
async def compose(request: CompositionRequest) -> UploadResponse:
    try:
        background = image_store.load(request.background_image_id)
        foreground = image_store.load(request.foreground_image_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    if request.segmentation_image_id and request.depth_image_id:
        try:
            segmentation = image_store.load(request.segmentation_image_id)
            depth = image_store.load(request.depth_image_id)
        except FileNotFoundError:
            analysis = background_service.analyze(background)
            segmentation = analysis.segmentation_image
            depth = analysis.depth_image
    else:
        analysis = background_service.analyze(background)
        segmentation = analysis.segmentation_image
        depth = analysis.depth_image

    result = composition_service.compose(
        background=background,
        foreground=foreground,
        depth=depth,
        segmentation=segmentation,
        request=request,
    )
    image_id = image_store.save(result)
    return UploadResponse(
        image_id=image_id,
        url=f"/api/images/{image_id}",
        width=result.width,
        height=result.height,
    )


@router.get("/images/{image_id}")
def get_image(image_id: str) -> FileResponse:
    path = image_store.path(image_id)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(path)
