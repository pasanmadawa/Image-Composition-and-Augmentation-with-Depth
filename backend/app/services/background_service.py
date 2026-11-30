from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from PIL import Image

from app.core.config import get_settings


@dataclass
class BackgroundAnalysis:
    segmentation_image: Image.Image
    depth_image: Image.Image
    objects: list[dict[str, Any]]


class BackgroundService:
    def __init__(self) -> None:
        self._mask2former_ready = False
        self._dpt_ready = False
        self._processor = None
        self._mask2former = None
        self._depth_pipeline = None
        self._label_map: dict[int, str] = {}

    def analyze(self, image: Image.Image) -> BackgroundAnalysis:
        rgb = image.convert("RGB")
        segmentation, objects = self._segment(rgb)
        depth = self._depth(rgb)
        return BackgroundAnalysis(
            segmentation_image=segmentation,
            depth_image=depth,
            objects=objects,
        )

    def _segment(self, image: Image.Image) -> tuple[Image.Image, list[dict[str, Any]]]:
        if self._ensure_mask2former():
            return self._segment_with_mask2former(image)
        return self._segment_fallback(image)

    def _depth(self, image: Image.Image) -> Image.Image:
        if self._ensure_dpt():
            return self._depth_with_dpt(image)
        return self._depth_fallback(image)

    def _ensure_mask2former(self) -> bool:
        if self._mask2former_ready:
            return True
        try:
            from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

            settings = get_settings()
            self._processor = AutoImageProcessor.from_pretrained(settings.mask2former_model)
            self._mask2former = Mask2FormerForUniversalSegmentation.from_pretrained(settings.mask2former_model)
            raw_label_map = getattr(self._mask2former.config, "id2label", {})
            self._label_map = {int(key): value for key, value in raw_label_map.items()}
            self._mask2former_ready = True
        except Exception:
            self._mask2former_ready = False
            self._label_map = {}
        return self._mask2former_ready

    def _ensure_dpt(self) -> bool:
        if self._dpt_ready:
            return True
        try:
            from transformers import pipeline

            settings = get_settings()
            self._depth_pipeline = pipeline("depth-estimation", model=settings.dpt_model)
            self._dpt_ready = True
        except Exception:
            self._dpt_ready = False
        return self._dpt_ready

    def _segment_with_mask2former(self, image: Image.Image) -> tuple[Image.Image, list[dict[str, Any]]]:
        import torch

        inputs = self._processor(images=image, return_tensors="pt")
        with torch.no_grad():
            outputs = self._mask2former(**inputs)
        result = self._processor.post_process_panoptic_segmentation(
            outputs,
            target_sizes=[image.size[::-1]],
        )[0]
        panoptic = result["segmentation"].cpu().numpy().astype(np.int32)
        segments = result["segments_info"]

        canvas = np.zeros((panoptic.shape[0], panoptic.shape[1], 3), dtype=np.uint8)
        objects: list[dict[str, Any]] = []
        for idx, segment in enumerate(segments):
            color = np.array(
                [(37 * (idx + 3)) % 255, (73 * (idx + 5)) % 255, (121 * (idx + 7)) % 255],
                dtype=np.uint8,
            )
            mask = panoptic == segment["id"]
            canvas[mask] = color
            label_id = int(segment["label_id"])
            record = self._object_record(
                mask=mask,
                object_id=int(segment["id"]),
                label_id=label_id,
                label_name=self._label_map.get(label_id, f"label-{label_id}"),
                color=[int(color[0]), int(color[1]), int(color[2])],
                isthing=bool(segment.get("was_fused", False) is False),
            )
            if record is not None:
                objects.append(record)
        return Image.fromarray(canvas, mode="RGB"), objects

    def _segment_fallback(self, image: Image.Image) -> tuple[Image.Image, list[dict[str, Any]]]:
        rgb = np.array(image)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        h, w = bgr.shape[:2]
        blur = cv2.GaussianBlur(bgr, (7, 7), 0)
        reshaped = blur.reshape((-1, 3)).astype(np.float32)
        _, labels, centers = cv2.kmeans(
            reshaped,
            5,
            None,
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 1.0),
            5,
            cv2.KMEANS_PP_CENTERS,
        )
        labels = labels.reshape((h, w))
        centers = centers.astype(np.uint8)
        segmented = centers[labels]
        objects: list[dict[str, Any]] = []
        for label_id in np.unique(labels):
            mask = labels == label_id
            color = centers[label_id]
            record = self._object_record(
                mask=mask,
                object_id=int(label_id),
                label_id=int(label_id),
                label_name=f"cluster-{int(label_id)}",
                color=[int(color[2]), int(color[1]), int(color[0])],
                isthing=True,
            )
            if record is not None:
                objects.append(record)
        return Image.fromarray(cv2.cvtColor(segmented, cv2.COLOR_BGR2RGB)), objects

    def _object_record(
        self,
        mask: np.ndarray,
        object_id: int,
        label_id: int,
        label_name: str,
        color: list[int],
        isthing: bool,
    ) -> dict[str, Any] | None:
        mask_uint8 = mask.astype(np.uint8)
        ys, xs = np.where(mask_uint8 > 0)
        if xs.size == 0 or ys.size == 0:
            return None

        contour = self._extract_contour(mask_uint8)
        center_x = int(round(xs.mean()))
        center_y = int(round(ys.mean()))
        bottom_y = int(ys.max())
        bottom_band = xs[ys >= max(0, bottom_y - 2)]
        foot_x = int(round(float(np.median(bottom_band)))) if bottom_band.size else center_x

        return {
            "id": object_id,
            "label_id": label_id,
            "label_name": label_name,
            "bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
            "area": int(mask_uint8.sum()),
            "isthing": isthing,
            "color": color,
            "center": [center_x, center_y],
            "foot": [foot_x, bottom_y],
            "contour": contour,
        }

    def _extract_contour(self, mask: np.ndarray) -> list[list[int]]:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return []

        contour = max(contours, key=cv2.contourArea)
        perimeter = cv2.arcLength(contour, True)
        epsilon = max(1.5, perimeter * 0.006)
        simplified = cv2.approxPolyDP(contour, epsilon, True)
        return [[int(point[0][0]), int(point[0][1])] for point in simplified]

    def _depth_with_dpt(self, image: Image.Image) -> Image.Image:
        result = self._depth_pipeline(image)
        depth = np.array(result["depth"]).astype(np.float32)
        depth = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        return Image.fromarray(depth, mode="L")

    def _depth_fallback(self, image: Image.Image) -> Image.Image:
        rgb = np.array(image)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        edges = cv2.magnitude(grad_x, grad_y)
        ramp = np.linspace(32, 224, gray.shape[0], dtype=np.float32)[:, None]
        depth = 0.35 * gray.astype(np.float32) + 0.25 * edges + 0.4 * ramp
        depth = cv2.GaussianBlur(depth, (11, 11), 0)
        depth = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        return Image.fromarray(depth, mode="L")


background_service = BackgroundService()
