from io import BytesIO
from typing import Literal

from PIL import Image, ImageDraw

from app.schemas.pipeline import Point


class ForegroundService:
    def extract_object(
        self,
        image: Image.Image,
        polygon: list[Point],
        extraction_mode: Literal["polygon", "rembg"] = "rembg",
    ) -> tuple[Image.Image, Image.Image]:
        mask = Image.new("L", image.size, 0)
        draw = ImageDraw.Draw(mask)
        draw.polygon([(point.x, point.y) for point in polygon], fill=255)

        bbox = mask.getbbox()
        if not bbox:
            cutout = image.copy()
            cutout.putalpha(mask)
            return cutout, mask

        cropped_image = image.crop(bbox).convert("RGBA")
        cropped_mask = mask.crop(bbox)

        selected_region = cropped_image.copy()
        selected_region.putalpha(cropped_mask)

        if extraction_mode == "polygon":
            return selected_region, cropped_mask

        refined = self._remove_background_with_rembg(selected_region)
        refined.putalpha(Image.eval(refined.getchannel("A"), lambda value: value if value > 12 else 0))
        return refined, refined.getchannel("A")

    def _remove_background_with_rembg(self, image: Image.Image) -> Image.Image:
        try:
            from rembg import remove
        except Exception:
            return image

        buffer = BytesIO()
        image.save(buffer, format="PNG")
        result = remove(buffer.getvalue())
        return Image.open(BytesIO(result)).convert("RGBA")


foreground_service = ForegroundService()
