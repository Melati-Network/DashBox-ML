"""Structured logging: emit JSONL logs for audit and reproducibility."""

import json
import logging
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional


class JSONLFormatter(logging.Formatter):
    """Format log records as JSON lines."""

    def __init__(self, run_id: Optional[str] = None):
        super().__init__()
        self.run_id = run_id or str(uuid.uuid4())[:8]

    def format(self, record: logging.LogRecord) -> str:
        log_entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "run_id": self.run_id,
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }
        # Add extra fields if present
        if hasattr(record, "event_type"):
            log_entry["event_type"] = record.event_type
        if hasattr(record, "metrics"):
            log_entry["metrics"] = record.metrics
        if hasattr(record, "model_name"):
            log_entry["model_name"] = record.model_name
        if hasattr(record, "stage"):
            log_entry["stage"] = record.stage
        if hasattr(record, "duration_ms"):
            log_entry["duration_ms"] = record.duration_ms
        if record.exc_info:
            log_entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(log_entry, default=str)


class PipelineLogger:
    """Structured logger for pipeline runs with JSONL output."""

    def __init__(
        self,
        log_dir: str = "logs",
        run_id: Optional[str] = None,
        console_level: int = logging.INFO,
        file_level: int = logging.DEBUG,
    ):
        self.run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # JSONL file handler
        self.log_path = self.log_dir / f"pipeline_{self.run_id}.jsonl"
        self.file_handler = logging.FileHandler(self.log_path, mode="a")
        self.file_handler.setLevel(file_level)
        self.file_handler.setFormatter(JSONLFormatter(run_id=self.run_id))

        # Console handler (human-readable)
        self.console_handler = logging.StreamHandler(sys.stdout)
        self.console_handler.setLevel(console_level)
        self.console_handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        )

        # Attach to root logger
        self.root_logger = logging.getLogger()
        self._original_handlers = list(self.root_logger.handlers)
        self.root_logger.handlers = []
        self.root_logger.addHandler(self.file_handler)
        self.root_logger.addHandler(self.console_handler)
        self.root_logger.setLevel(min(console_level, file_level))

    def log_event(
        self,
        event_type: str,
        message: str,
        stage: Optional[str] = None,
        metrics: Optional[Dict] = None,
        model_name: Optional[str] = None,
        duration_ms: Optional[float] = None,
        level: int = logging.INFO,
    ) -> None:
        """Emit a structured event log."""
        extra = {"event_type": event_type}
        if stage:
            extra["stage"] = stage
        if metrics:
            extra["metrics"] = metrics
        if model_name:
            extra["model_name"] = model_name
        if duration_ms is not None:
            extra["duration_ms"] = duration_ms

        self.root_logger.log(level, message, extra=extra)

    def log_model_training(
        self,
        model_name: str,
        metrics: Dict[str, Any],
        duration_ms: float,
        stage: str = "training",
    ) -> None:
        """Log a model training completion event."""
        self.log_event(
            event_type="model_training_complete",
            message=f"Model {model_name} training complete",
            stage=stage,
            model_name=model_name,
            metrics=metrics,
            duration_ms=duration_ms,
        )

    def log_pipeline_start(self, config: Optional[Dict] = None) -> None:
        """Log pipeline start event."""
        self.log_event(
            event_type="pipeline_start",
            message="Pipeline started",
            stage="pipeline",
            metrics={"config": config} if config else None,
        )

    def log_pipeline_end(self, success: bool = True, summary: Optional[Dict] = None) -> None:
        """Log pipeline end event."""
        self.log_event(
            event_type="pipeline_end",
            message="Pipeline completed" if success else "Pipeline failed",
            stage="pipeline",
            metrics=summary or {},
            level=logging.INFO if success else logging.ERROR,
        )

    def close(self) -> None:
        """Restore original logging handlers."""
        self.root_logger.handlers = self._original_handlers
        self.file_handler.close()
        self.console_handler.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False
