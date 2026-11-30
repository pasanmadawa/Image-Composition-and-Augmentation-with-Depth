from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from app.schemas.pipeline import CompositionRequest


class CompositionService:
    def compose(
        self,
        background: Image.Image,
        foreground: Image.Image,
        depth: Image.Image,
        segmentation: Image.Image,
        request: CompositionRequest,
    ) -> Image.Image:
        bg = background.convert("RGBA")
        fg = foreground.convert("RGBA")
        depth_np = np.array(depth.convert("L"))

        scaled_size = (
            max(1, int(fg.width * request.placement.scale)),
            max(1, int(fg.height * request.placement.scale)),
        )
        fg = fg.resize(scaled_size, Image.LANCZOS)

        x = request.placement.x
        y = request.placement.y
        subject_layer = Image.new("RGBA", bg.size, (0, 0, 0, 0))
        subject_layer.alpha_composite(fg, (x, y))
        subject_layer = self._occlude_with_scene(subject_layer, depth_np, segmentation, request)

        if request.harmonize:
            subject_layer = self._harmonize(bg, subject_layer)

        layer = subject_layer
        if request.shadow:
            layer = self._apply_shadow(subject_layer, offset=(18, 20), blur=18, opacity=90)

        result = Image.alpha_composite(bg, layer)

        if request.mode == "refine":
            result = self._pseudo_diffusion_refine(result, depth_np, request.diffusion_strength)

        return result

    def _occlude_with_scene(
        self,
        placed_layer: Image.Image,
        depth_np: np.ndarray,
        segmentation: Image.Image,
        request: CompositionRequest,
    ) -> Image.Image:
        alpha = np.array(placed_layer.getchannel("A")).astype(np.float32)
        if alpha.max() == 0:
            return placed_layer

        subject_pixels = alpha > 12
        placement_mode = request.placement.placement_mode
        target_mask = self._target_object_mask(segmentation, request)
        larger_values_closer = self._depth_values_closer(depth_np)
        reference_depth = self._reference_depth(depth_np, target_mask, subject_pixels)
        mode_offset = {
            "front": 34.0,
            "behind": -34.0,
            "inside": -8.0,
            "left": 0.0,
            "right": 0.0,
        }
        foreground_depth = self._shift_depth(
            reference_depth + request.placement.depth_bias,
            mode_offset.get(placement_mode, 0.0),
            larger_values_closer,
        )

        if placement_mode == "front":
            occlusion_mask = self._scene_occlusion_mask(
                depth_np,
                foreground_depth,
                larger_values_closer,
                margin=22.0,
            )
            if target_mask is not None:
                occlusion_mask = np.where(target_mask > 0, 0, occlusion_mask).astype(np.uint8)
        elif placement_mode == "behind":
            occlusion_mask = self._scene_occlusion_mask(
                depth_np,
                foreground_depth,
                larger_values_closer,
                margin=10.0,
            )
            target_occluder = self._target_object_occluder(target_mask, request, depth_np.shape)
            if target_occluder is not None:
                occlusion_mask = np.maximum(
                    occlusion_mask,
                    ((target_occluder > 0) & subject_pixels).astype(np.uint8) * 255,
                )
        else:
            occlusion_mask = self._scene_occlusion_mask(
                depth_np,
                foreground_depth,
                larger_values_closer,
                margin=14.0,
            )
            if target_mask is not None:
                occlusion_mask = np.maximum(occlusion_mask, ((target_mask > 0) & subject_pixels).astype(np.uint8) * 255)

        occlusion_mask = (occlusion_mask > 0).astype(np.uint8) * 255
        occlusion = Image.fromarray(occlusion_mask, mode="L").filter(ImageFilter.GaussianBlur(2))
        occlusion_arr = np.array(occlusion).astype(np.float32) / 255.0
        visible_alpha = np.clip(alpha * (1.0 - occlusion_arr), 0.0, 255.0).astype(np.uint8)

        visible_layer = placed_layer.copy()
        visible_layer.putalpha(Image.fromarray(visible_alpha, mode="L"))
        return visible_layer

    def _reference_depth(
        self,
        depth_np: np.ndarray,
        target_mask: np.ndarray | None,
        subject_pixels: np.ndarray,
    ) -> float:
        if target_mask is not None and target_mask.max() > 0:
            target_pixels = target_mask > 0
            if target_pixels.any():
                return float(np.quantile(depth_np[target_pixels], 0.55))
        if subject_pixels.any():
            return float(np.quantile(depth_np[subject_pixels], 0.55))
        return float(depth_np.mean())

    def _depth_values_closer(self, depth_np: np.ndarray) -> bool:
        split_index = max(1, int(depth_np.shape[0] * 0.2))
        top_mean = float(depth_np[:split_index].mean())
        bottom_mean = float(depth_np[-split_index:].mean())
        return bottom_mean >= top_mean

    def _shift_depth(self, depth_value: float, toward_camera: float, larger_values_closer: bool) -> float:
        if larger_values_closer:
            return float(np.clip(depth_value + toward_camera, 0.0, 255.0))
        return float(np.clip(depth_value - toward_camera, 0.0, 255.0))

    def _scene_occlusion_mask(
        self,
        depth_np: np.ndarray,
        foreground_depth: float,
        larger_values_closer: bool,
        margin: float,
    ) -> np.ndarray:
        if larger_values_closer:
            return (depth_np > foreground_depth + margin).astype(np.uint8) * 255
        return (depth_np < foreground_depth - margin).astype(np.uint8) * 255

    def _target_object_mask(self, segmentation: Image.Image, request: CompositionRequest) -> np.ndarray | None:
        color = request.placement.target_object_color
        if not color or len(color) != 3:
            return None

        seg_rgb = np.array(segmentation.convert("RGB")).astype(np.int16)
        target = np.array(color, dtype=np.int16)
        diff = np.abs(seg_rgb - target)
        mask = (diff.max(axis=2) <= 3).astype(np.uint8) * 255

        if mask.max() == 0 and request.placement.target_object_bbox:
            x1, y1, x2, y2 = [int(value) for value in request.placement.target_object_bbox]
            y1 = max(0, y1)
            y2 = min(mask.shape[0] - 1, y2)
            x1 = max(0, x1)
            x2 = min(mask.shape[1] - 1, x2)
            if x2 >= x1 and y2 >= y1:
                mask[y1 : y2 + 1, x1 : x2 + 1] = 255

        return mask

    def _target_object_occluder(
        self,
        target_mask: np.ndarray | None,
        request: CompositionRequest,
        canvas_shape: tuple[int, int],
    ) -> np.ndarray | None:
        bbox = request.placement.target_object_bbox
        if target_mask is None and not bbox:
            return None

        canvas_height, canvas_width = canvas_shape
        occluder = np.zeros((canvas_height, canvas_width), dtype=np.uint8)

        if bbox:
            x1, y1, x2, y2 = [int(value) for value in bbox]
            x1 = max(0, min(canvas_width - 1, x1))
            x2 = max(0, min(canvas_width - 1, x2))
            y1 = max(0, min(canvas_height - 1, y1))
            y2 = max(0, min(canvas_height - 1, y2))
            if x2 >= x1 and y2 >= y1:
                occluder[y1 : y2 + 1, x1 : x2 + 1] = 255

        if target_mask is not None and target_mask.max() > 0:
            solid_target = cv2.morphologyEx(target_mask, cv2.MORPH_CLOSE, np.ones((15, 15), dtype=np.uint8))
            solid_target = cv2.dilate(solid_target, np.ones((9, 9), dtype=np.uint8), iterations=1)
            occluder = np.maximum(occluder, solid_target)

        if occluder.max() == 0:
            return None

        softened = cv2.GaussianBlur(occluder, (0, 0), sigmaX=1.8)
        return (softened > 8).astype(np.uint8) * 255

    def _harmonize(
        self,
        background: Image.Image,
        placed_layer: Image.Image,
    ) -> Image.Image:
        mask = placed_layer.getchannel("A")
        if not mask.getbbox():
            return placed_layer

        bg_arr = np.array(background.convert("RGB")).astype(np.float32)
        fg_arr = np.array(placed_layer.convert("RGB")).astype(np.float32)
        mask_arr = np.array(mask).astype(np.uint8)

        subject_pixels = mask_arr > 0
        if subject_pixels.sum() == 0:
            return placed_layer

        kernel = np.ones((33, 33), dtype=np.uint8)
        outer_ring = cv2.dilate(mask_arr, kernel, iterations=1) > 0
        local_background = outer_ring & ~subject_pixels
        if local_background.sum() < 64:
            local_background = ~subject_pixels

        bg_mean = bg_arr[local_background].mean(axis=0)
        bg_std = np.maximum(bg_arr[local_background].std(axis=0), 1.0)
        fg_mean = fg_arr[subject_pixels].mean(axis=0)
        fg_std = np.maximum(fg_arr[subject_pixels].std(axis=0), 1.0)

        shift = np.clip(bg_mean - fg_mean, -28.0, 28.0)
        contrast = np.clip(bg_std / fg_std, 0.85, 1.15)
        adjusted = (fg_arr[subject_pixels] - fg_mean) * contrast + fg_mean + shift * 0.7
        fg_arr[subject_pixels] = np.clip(adjusted, 0, 255)

        feather = cv2.GaussianBlur(mask_arr.astype(np.float32) / 255.0, (0, 0), sigmaX=3.2)
        background_mix = bg_arr * (1.0 - feather[..., None]) + fg_arr * feather[..., None]
        fg_arr = np.where(subject_pixels[..., None], background_mix, fg_arr)

        harmonized = Image.fromarray(fg_arr.astype(np.uint8), mode="RGB").convert("RGBA")
        harmonized.putalpha(mask)
        return harmonized

    def _apply_shadow(
        self,
        placed_layer: Image.Image,
        offset: tuple[int, int],
        blur: int,
        opacity: int,
    ) -> Image.Image:
        alpha = placed_layer.getchannel("A")
        shadow = Image.new("RGBA", placed_layer.size, (0, 0, 0, 0))
        shadow_mask = ImageEnhance.Brightness(alpha).enhance(opacity / 255.0)
        shadow.putalpha(shadow_mask)
        shadow = shadow.filter(ImageFilter.GaussianBlur(blur))

        shifted_shadow = Image.new("RGBA", placed_layer.size, (0, 0, 0, 0))
        shifted_shadow.alpha_composite(shadow, offset)
        return Image.alpha_composite(shifted_shadow, placed_layer)

    def _pseudo_diffusion_refine(
        self,
        image: Image.Image,
        depth_np: np.ndarray,
        strength: float,
    ) -> Image.Image:
        rgb = np.array(image.convert("RGB"))
        smooth = cv2.bilateralFilter(rgb, d=7, sigmaColor=40, sigmaSpace=20)
        depth_norm = cv2.normalize(depth_np, None, 0.0, 1.0, cv2.NORM_MINMAX)
        weight = np.clip((0.18 + depth_norm * 0.2) * strength, 0.0, 0.45)
        mixed = rgb.astype(np.float32) * (1.0 - weight[..., None]) + smooth.astype(np.float32) * weight[..., None]
        sharpen = cv2.GaussianBlur(mixed, (0, 0), sigmaX=1.3)
        refined = cv2.addWeighted(mixed.astype(np.uint8), 1.18, sharpen.astype(np.uint8), -0.18, 0)
        return Image.fromarray(refined, mode="RGB").convert("RGBA")


composition_service = CompositionService()
