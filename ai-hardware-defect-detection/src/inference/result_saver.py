"""Save prediction results as images, labels, JSON, and video."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from src.utils.config_loader import PROJECT_ROOT
from src.utils.logger import get_logger

logger = get_logger(__name__)


class ResultSaver:
    """Persist inference outputs to configured directories."""

    def __init__(self, config: Dict[str, Any]):
        out_cfg = config.get("output", {})
        save_dir = out_cfg.get("save_dir", "./results/predictions")
        self.save_dir = Path(save_dir)
        if not self.save_dir.is_absolute():
            self.save_dir = PROJECT_ROOT / self.save_dir
        self.save_dir.mkdir(parents=True, exist_ok=True)

        self.save_images = out_cfg.get("save_images", True)
        self.save_txt = out_cfg.get("save_txt", True)
        self.save_json = out_cfg.get("save_json", True)
        self.save_crops = out_cfg.get("save_crops", False)

    def _session_dir(self, session_id: str) -> Path:
        path = self.save_dir / session_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def get_video_output_path(self, source_name: str, session_id: str) -> Path:
        session = self._session_dir(session_id)
        stem = Path(source_name).stem
        return session / f"{stem}_annotated.mp4"

    def save_image_result(
        self,
        annotated: np.ndarray,
        detections: List[Dict[str, Any]],
        defect_counts: Dict[str, int],
        source_name: str,
        session_id: str,
    ) -> Dict[str, str]:
        session = self._session_dir(session_id)
        stem = Path(source_name).stem
        saved: Dict[str, str] = {}

        if self.save_images:
            img_path = session / f"{stem}_annotated.jpg"
            cv2.imwrite(str(img_path), annotated)
            saved["annotated_image"] = str(img_path)
            logger.info(f"Saved annotated image: {img_path}")

        if self.save_txt:
            txt_path = session / f"{stem}.txt"
            self._write_yolo_labels(txt_path, detections, annotated.shape)
            saved["labels_txt"] = str(txt_path)

        if self.save_json:
            json_path = session / f"{stem}_results.json"
            payload = {
                "source": source_name,
                "session_id": session_id,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "detections": detections,
                "defect_counts": defect_counts,
                "total_defects": sum(defect_counts.values()),
            }
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            saved["results_json"] = str(json_path)

        return saved

    def save_video_result(
        self,
        frame_results: List[Dict[str, Any]],
        cumulative_counts: Dict[str, int],
        source_name: str,
        session_id: str,
        output_video: Optional[str] = None,
        fps: float = 30.0,
        frames_processed: int = 0,
        elapsed_seconds: float = 0.0,
    ) -> Dict[str, str]:
        session = self._session_dir(session_id)
        stem = Path(source_name).stem
        saved: Dict[str, str] = {}

        if output_video:
            saved["annotated_video"] = output_video

        if self.save_json:
            json_path = session / f"{stem}_video_results.json"
            payload = {
                "source": source_name,
                "session_id": session_id,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "frames_processed": frames_processed,
                "fps": fps,
                "elapsed_seconds": elapsed_seconds,
                "cumulative_defect_counts": cumulative_counts,
                "total_defects": sum(cumulative_counts.values()),
                "frame_results": frame_results,
            }
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            saved["results_json"] = str(json_path)
            logger.info(f"Saved video results: {json_path}")

        return saved

    def _write_yolo_labels(
        self,
        path: Path,
        detections: List[Dict[str, Any]],
        image_shape: tuple,
    ) -> None:
        h, w = image_shape[:2]
        lines = []
        for det in detections:
            bbox = det["bbox"]
            x_center = ((bbox["x1"] + bbox["x2"]) / 2) / w
            y_center = ((bbox["y1"] + bbox["y2"]) / 2) / h
            bw = (bbox["x2"] - bbox["x1"]) / w
            bh = (bbox["y2"] - bbox["y1"]) / h
            lines.append(
                f"{det['class_id']} {x_center:.6f} {y_center:.6f} {bw:.6f} {bh:.6f}"
            )
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
