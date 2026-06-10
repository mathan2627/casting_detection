"""Training metrics parsing, reporting, and visualization helpers."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from src.utils.config_loader import PROJECT_ROOT
from src.utils.logger import get_logger

logger = get_logger(__name__)


class MetricsReporter:
    """Parse and report YOLO training/validation metrics."""

    METRIC_KEYS = [
        "metrics/precision(B)",
        "metrics/recall(B)",
        "metrics/mAP50(B)",
        "metrics/mAP50-95(B)",
    ]

    DISPLAY_NAMES = {
        "metrics/precision(B)": "Precision",
        "metrics/recall(B)": "Recall",
        "metrics/mAP50(B)": "mAP@50",
        "metrics/mAP50-95(B)": "mAP@50-95",
    }

    def __init__(self, run_dir: str | Path):
        self.run_dir = Path(run_dir)
        if not self.run_dir.is_absolute():
            self.run_dir = PROJECT_ROOT / self.run_dir

    def find_results_csv(self) -> Optional[Path]:
        """Locate results.csv inside a training run directory."""
        candidates = [
            self.run_dir / "results.csv",
            self.run_dir / "weights" / "results.csv",
        ]
        for path in candidates:
            if path.exists():
                return path
        for path in self.run_dir.rglob("results.csv"):
            return path
        return None

    def load_results_dataframe(self) -> Optional[pd.DataFrame]:
        csv_path = self.find_results_csv()
        if csv_path is None:
            logger.warning(f"No results.csv found in {self.run_dir}")
            return None
        return pd.read_csv(csv_path)

    def get_best_epoch_metrics(self) -> Dict[str, float]:
        """Return metrics from the epoch with highest mAP50-95."""
        df = self.load_results_dataframe()
        if df is None or df.empty:
            return {}

        map_col = "metrics/mAP50-95(B)"
        if map_col not in df.columns:
            return self._last_row_metrics(df)

        best_idx = df[map_col].idxmax()
        return self._extract_metrics(df.loc[best_idx])

    def get_final_epoch_metrics(self) -> Dict[str, float]:
        """Return metrics from the last training epoch."""
        df = self.load_results_dataframe()
        if df is None or df.empty:
            return {}
        return self._extract_metrics(df.iloc[-1])

    def _last_row_metrics(self, df: pd.DataFrame) -> Dict[str, float]:
        return self._extract_metrics(df.iloc[-1])

    def _extract_metrics(self, row: pd.Series) -> Dict[str, float]:
        metrics: Dict[str, float] = {}
        for key in self.METRIC_KEYS:
            if key in row.index and pd.notna(row[key]):
                display = self.DISPLAY_NAMES.get(key, key)
                metrics[display] = round(float(row[key]), 4)
        if "epoch" in row.index:
            metrics["epoch"] = int(row["epoch"])
        return metrics

    def get_training_history(self) -> List[Dict[str, Any]]:
        """Return per-epoch metric history as a list of dicts."""
        df = self.load_results_dataframe()
        if df is None:
            return []

        history = []
        for _, row in df.iterrows():
            entry: Dict[str, Any] = {}
            if "epoch" in row.index:
                entry["epoch"] = int(row["epoch"])
            for key in self.METRIC_KEYS:
                if key in row.index and pd.notna(row[key]):
                    display = self.DISPLAY_NAMES.get(key, key)
                    entry[display] = round(float(row[key]), 4)
            history.append(entry)
        return history

    def save_metrics_report(self, output_path: str | Path | None = None) -> Path:
        """Write a JSON metrics summary to disk."""
        if output_path is None:
            output_path = self.run_dir / "metrics_summary.json"
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        report = {
            "run_dir": str(self.run_dir),
            "best_epoch_metrics": self.get_best_epoch_metrics(),
            "final_epoch_metrics": self.get_final_epoch_metrics(),
            "training_history": self.get_training_history(),
        }
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        logger.info(f"Metrics report saved to {output_path}")
        return output_path

    def print_summary(self) -> None:
        """Log a human-readable metrics summary."""
        best = self.get_best_epoch_metrics()
        final = self.get_final_epoch_metrics()
        if not best and not final:
            logger.warning("No metrics available to report.")
            return

        logger.info("=" * 50)
        logger.info("TRAINING METRICS SUMMARY")
        logger.info("=" * 50)
        if best:
            epoch = best.pop("epoch", "N/A")
            logger.info(f"Best epoch: {epoch}")
            for name, value in best.items():
                logger.info(f"  {name}: {value:.4f}")
        if final:
            epoch = final.pop("epoch", "N/A")
            logger.info(f"Final epoch: {epoch}")
            for name, value in final.items():
                logger.info(f"  {name}: {value:.4f}")
        logger.info("=" * 50)

    @staticmethod
    def parse_validation_results(results: Any) -> Dict[str, float]:
        """Parse metrics from ultralytics validation results object."""
        metrics: Dict[str, float] = {}
        if results is None:
            return metrics

        box = getattr(results, "box", None)
        if box is not None:
            mapping = {
                "Precision": getattr(box, "mp", None) or getattr(box, "p", None),
                "Recall": getattr(box, "mr", None) or getattr(box, "r", None),
                "mAP@50": getattr(box, "map50", None),
                "mAP@50-95": getattr(box, "map", None),
            }
            for name, value in mapping.items():
                if value is not None:
                    metrics[name] = round(float(value), 4)
        return metrics
