"""Unified defect detection for images, videos, and webcam streams."""

import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple, Union

import cv2
import numpy as np
from ultralytics import YOLO

from src.inference.result_saver import ResultSaver
from src.inference.visualizer import DetectionVisualizer
from src.utils.config_loader import PROJECT_ROOT, get_class_names, load_inference_config
from src.utils.device_utils import get_device
from src.utils.logger import get_logger

logger = get_logger(__name__)


class DefectDetector:
    """Run YOLOv11 inference on images, videos, or live webcam feeds."""

    def __init__(
        self,
        config_path: str | Path | None = None,
        weights: str | Path | None = None,
        dataset_yaml: str | Path | None = None,
    ):
        self.config = load_inference_config() if config_path is None else self._load_config(config_path)
        self.weights = self._resolve_weights(weights)
        self.class_names = get_class_names(dataset_yaml)
        self.device = get_device(self.config.get("model", {}).get("device", ""))
        self.model = YOLO(str(self.weights))
        self.visualizer = DetectionVisualizer(self.class_names, self.config)
        self.saver = ResultSaver(self.config)
        logger.info(f"DefectDetector loaded: {self.weights} | device={self.device}")


    def _load_config(self, path: str | Path) -> Dict[str, Any]:
        from src.utils.config_loader import load_yaml
        return load_yaml(path)

    def _resolve_weights(self, weights: str | Path | None) -> Path:
        if weights:
            path = Path(weights)
            if not path.is_absolute():
                path = PROJECT_ROOT / path
            if not path.exists():
                raise FileNotFoundError(f"Weights not found: {path}")
            return path

        cfg_weights = self.config.get("model", {}).get("weights", "./models/weights/best.pt")
        path = Path(cfg_weights)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        if not path.exists():
            raise FileNotFoundError(
                f"Model weights not found: {path}\n"
                "Train a model first or update inference_config.yaml."
            )
        return path

    def _predict_kwargs(self) -> Dict[str, Any]:
        inf = self.config.get("inference", {})
        return {
            "conf": inf.get("confidence_threshold", 0.25),
            "iou": inf.get("iou_threshold", 0.45),
            "imgsz": inf.get("image_size", 640),
            "max_det": inf.get("max_detections", 300),
            "agnostic_nms": inf.get("agnostic_nms", False),
            "augment": inf.get("augment", False),
            "device": self.device,
            "verbose": False,
        }

    def predict_image(
        self,
        source: Union[str, Path, np.ndarray],
        save: bool = True,
        output_subdir: str | None = None,
    ) -> Dict[str, Any]:
        """Run detection on a single image."""
        source_path = None
        if isinstance(source, (str, Path)):
            source_path = Path(source)
            if not source_path.is_absolute():
                source_path = PROJECT_ROOT / source_path
            if not source_path.exists():
                raise FileNotFoundError(f"Image not found: {source_path}")

        results = self.model.predict(source=str(source_path) if source_path else source, **self._predict_kwargs())
        result = results[0]

        annotated = self.visualizer.draw(result)
        detections = self._parse_detections(result)
        defect_counts = self._count_by_class(detections)

        session_id = output_subdir or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
        saved_paths: Dict[str, str] = {}

        if save:
            saved_paths = self.saver.save_image_result(
                annotated,
                detections,
                defect_counts,
                source_name=source_path.name if source_path else "frame.jpg",
                session_id=session_id,
            )

        return {
            "type": "image",
            "source": str(source_path) if source_path else "array",
            "session_id": session_id,
            "detections": detections,
            "defect_counts": defect_counts,
            "total_defects": sum(defect_counts.values()),
            "annotated_image": annotated,
            "saved_paths": saved_paths,
        }

    def predict_images_batch(
        self,
        sources: List[Union[str, Path]],
        save: bool = True,
    ) -> List[Dict[str, Any]]:
        """Run detection on multiple images."""
        outputs = []
        session_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
        for source in sources:
            out = self.predict_image(source, save=save, output_subdir=session_id)
            outputs.append(out)
        return outputs

    def predict_video(
        self,
        source: Union[str, Path, int],
        save: bool = True,
        display: bool = False,
        output_subdir: str | None = None,
    ) -> Dict[str, Any]:
        """Run detection on a video file or webcam index."""
        is_webcam = isinstance(source, int)
        source_path = None

        if not is_webcam:
            source_path = Path(source)
            if not source_path.is_absolute():
                source_path = PROJECT_ROOT / source_path
            if not source_path.exists():
                raise FileNotFoundError(f"Video not found: {source_path}")

        cap = cv2.VideoCapture(int(source) if is_webcam else str(source_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {source}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not is_webcam else 0

        video_cfg = self.config.get("video", {})
        fps_override = video_cfg.get("fps_override", 0)
        frame_skip = video_cfg.get("frame_skip", 0)
        out_fps = fps_override if fps_override > 0 else fps

        session_id = output_subdir or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
        source_name = f"webcam_{source}" if is_webcam else source_path.name

        writer = None
        output_video_path = None
        if save and not is_webcam:
            output_video_path = self.saver.get_video_output_path(source_name, session_id)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(output_video_path), fourcc, out_fps, (width, height))

        all_detections: List[Dict[str, Any]] = []
        cumulative_counts: Dict[str, int] = {name: 0 for name in self.class_names.values()}
        frame_idx = 0
        processed = 0
        start = time.time()

        predict_kw = self._predict_kwargs()

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_skip > 0 and frame_idx % (frame_skip + 1) != 0:
                frame_idx += 1
                continue

            results = self.model.predict(source=frame, **predict_kw)
            result = results[0]
            annotated = self.visualizer.draw(result, frame_counts=True)
            dets = self._parse_detections(result)
            counts = self._count_by_class(dets)

            for cls, cnt in counts.items():
                cumulative_counts[cls] = cumulative_counts.get(cls, 0) + cnt

            all_detections.append({"frame": frame_idx, "detections": dets, "counts": counts})

            if writer is not None:
                writer.write(annotated)
            if display:
                cv2.imshow("Defect Detection", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            processed += 1
            frame_idx += 1

            if is_webcam and processed >= 300:
                break

        cap.release()
        if writer is not None:
            writer.release()
        if display:
            cv2.destroyAllWindows()

        elapsed = time.time() - start
        saved_paths: Dict[str, str] = {}

        if save:
            saved_paths = self.saver.save_video_result(
                all_detections,
                cumulative_counts,
                source_name=source_name,
                session_id=session_id,
                output_video=str(output_video_path) if output_video_path else None,
                fps=out_fps,
                frames_processed=processed,
                elapsed_seconds=round(elapsed, 2),
            )

        return {
            "type": "webcam" if is_webcam else "video",
            "source": str(source),
            "session_id": session_id,
            "total_frames": total_frames,
            "frames_processed": processed,
            "fps": out_fps,
            "defect_counts": cumulative_counts,
            "total_defects": sum(cumulative_counts.values()),
            "elapsed_seconds": round(elapsed, 2),
            "saved_paths": saved_paths,
            "frame_results": all_detections,
        }

    def predict_webcam(
        self,
        camera_index: int = 0,
        save: bool = True,
        display: bool = True,
    ) -> Dict[str, Any]:
        """Real-time defect detection from webcam."""
        return self.predict_video(source=camera_index, save=save, display=display)

    def stream_webcam(
        self,
        camera_index: int = 0,
    ) -> Generator[Tuple[np.ndarray, Dict[str, Any]], None, None]:
        """Yield annotated frames and detection metadata for streaming APIs."""
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open webcam index {camera_index}")

        predict_kw = self._predict_kwargs()

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                results = self.model.predict(source=frame, **predict_kw)
                result = results[0]
                annotated = self.visualizer.draw(result, frame_counts=True)
                dets = self._parse_detections(result)
                counts = self._count_by_class(dets)

                meta = {
                    "detections": dets,
                    "defect_counts": counts,
                    "total_defects": sum(counts.values()),
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
                yield annotated, meta
        finally:
            cap.release()

    def _parse_detections(self, result) -> List[Dict[str, Any]]:
        detections = []
        boxes = result.boxes
        if boxes is None:
            return detections

        for i in range(len(boxes)):
            cls_id = int(boxes.cls[i].item())
            conf = float(boxes.conf[i].item())
            xyxy = boxes.xyxy[i].cpu().numpy().tolist()
            class_name = self.class_names.get(cls_id, f"class_{cls_id}")
            detections.append({
                "class_id": cls_id,
                "class_name": class_name,
                "confidence": round(conf, 4),
                "bbox": {
                    "x1": round(xyxy[0], 2),
                    "y1": round(xyxy[1], 2),
                    "x2": round(xyxy[2], 2),
                    "y2": round(xyxy[3], 2),
                },
            })
        return detections

    def _count_by_class(self, detections: List[Dict[str, Any]]) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for det in detections:
            name = det["class_name"]
            counts[name] = counts.get(name, 0) + 1
        return counts

    def get_model_info(self) -> Dict[str, Any]:
        """Return model metadata for dashboard/API."""
        from src.utils.device_utils import device_info

        return {
            "weights": str(self.weights),
            "device": self.device,
            "classes": self.class_names,
            "num_classes": len(self.class_names),
            "confidence_threshold": self.config.get("inference", {}).get("confidence_threshold", 0.25),
            "iou_threshold": self.config.get("inference", {}).get("iou_threshold", 0.45),
            "image_size": self.config.get("inference", {}).get("image_size", 640),
            "hardware": device_info(),
        }
