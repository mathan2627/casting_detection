"""Draw bounding boxes, labels, confidence scores, and defect counts."""

from typing import Any, Dict, Optional

import cv2
import numpy as np

from src.utils.logger import get_logger

logger = get_logger(__name__)


class DetectionVisualizer:
    """Annotate detection results on images and video frames."""

    COLORS = [
        (0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0),
        (255, 0, 255), (0, 255, 255), (128, 0, 255), (255, 128, 0),
        (0, 128, 255), (128, 255, 0), (255, 0, 128), (0, 255, 128),
    ]

    def __init__(self, class_names: Dict[int, str], config: Dict[str, Any]):
        self.class_names = class_names
        out_cfg = config.get("output", {})
        self.line_thickness = out_cfg.get("line_thickness", 2)
        self.font_scale = out_cfg.get("font_size", 0.5)
        self.show_labels = out_cfg.get("show_labels", True)
        self.show_conf = out_cfg.get("show_conf", True)
        self.show_boxes = out_cfg.get("show_boxes", True)

    def _color_for_class(self, class_id: int) -> tuple:
        return self.COLORS[class_id % len(self.COLORS)]

    def draw(
        self,
        result,
        frame_counts: bool = True,
        image: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Draw detections on image. Returns annotated BGR numpy array."""
        if image is not None:
            annotated = image.copy()
        else:
            annotated = result.orig_img.copy()

        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            self._draw_summary_panel(annotated, {})
            return annotated

        class_counts: Dict[str, int] = {}

        for i in range(len(boxes)):
            cls_id = int(boxes.cls[i].item())
            conf = float(boxes.conf[i].item())
            xyxy = boxes.xyxy[i].cpu().numpy().astype(int)
            class_name = self.class_names.get(cls_id, f"class_{cls_id}")
            class_counts[class_name] = class_counts.get(class_name, 0) + 1

            color = self._color_for_class(cls_id)

            if self.show_boxes:
                cv2.rectangle(
                    annotated,
                    (xyxy[0], xyxy[1]),
                    (xyxy[2], xyxy[3]),
                    color,
                    self.line_thickness,
                )

            label_parts = []
            if self.show_labels:
                label_parts.append(class_name)
            if self.show_conf:
                label_parts.append(f"{conf:.2f}")

            if label_parts:
                label = " ".join(label_parts)
                self._draw_label(annotated, label, xyxy[0], xyxy[1], color)

        if frame_counts:
            self._draw_summary_panel(annotated, class_counts)

        return annotated

    def _draw_label(
        self,
        image: np.ndarray,
        label: str,
        x: int,
        y: int,
        color: tuple,
    ) -> None:
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = self.font_scale
        thickness = max(1, int(self.line_thickness * 0.75))
        (tw, th), baseline = cv2.getTextSize(label, font, scale, thickness)

        y1 = max(y - th - baseline - 4, 0)
        cv2.rectangle(image, (x, y1), (x + tw + 4, y + 2), color, -1)
        cv2.putText(image, label, (x + 2, y - 2), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)

    def _draw_summary_panel(
        self,
        image: np.ndarray,
        class_counts: Dict[str, int],
    ) -> None:
        """Draw defect count summary in top-left corner."""
        h, w = image.shape[:2]
        panel_h = 30 + len(class_counts) * 22 + 10
        panel_w = min(280, w - 20)
        overlay = image.copy()

        cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, image, 0.4, 0, image)

        font = cv2.FONT_HERSHEY_SIMPLEX
        total = sum(class_counts.values())
        y = 32
        cv2.putText(
            image,
            f"Defects: {total}",
            (18, y),
            font,
            0.55,
            (0, 255, 128),
            2,
            cv2.LINE_AA,
        )
        y += 24
        for name, count in sorted(class_counts.items()):
            cv2.putText(
                image,
                f"  {name}: {count}",
                (18, y),
                font,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            y += 22
