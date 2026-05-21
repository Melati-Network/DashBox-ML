"""Structured logging: emit JSONL logs for audit and reproducibility.

Two files are written per run:

* ``logs/pipeline_<run_id>.jsonl`` — machine-readable structured events,
  one JSON object per line. Used by tooling.
* ``logs/pipeline_<run_id>.log``  — auditor-friendly plain text with
  banner, stage markers, captured stdout/stderr from sub-processes, and
  a final summary footer. Used in role-auditor discussions.

The JSONL file existed before; the .log file is the D-tier auditor
artifact added so a single attachment captures everything that
happened during a pipeline run.
"""

import json
import logging
import os
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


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


def _git_rev_short() -> str:
    """Return short git HEAD rev, or empty string if not in a git tree."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL, timeout=2)
        return out.decode().strip()
    except Exception:
        return ""


def _git_branch() -> str:
    """Return current git branch, or empty string."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            stderr=subprocess.DEVNULL, timeout=2)
        return out.decode().strip()
    except Exception:
        return ""


class PipelineLogger:
    """Structured logger for pipeline runs.

    Writes two artefacts per run:

    * ``pipeline_<run_id>.jsonl`` — one JSON object per log record, for
      machine consumption.
    * ``pipeline_<run_id>.log``   — auditor-friendly plain text with
      banner, stage markers, line-by-line captured sub-process output,
      and a summary footer.
    """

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
        self._started_at = time.time()
        self._stage_results: List[Dict[str, Any]] = []

        # JSONL file handler (machine-readable)
        self.log_path = self.log_dir / f"pipeline_{self.run_id}.jsonl"
        self.file_handler = logging.FileHandler(self.log_path, mode="a", encoding="utf-8")
        self.file_handler.setLevel(file_level)
        self.file_handler.setFormatter(JSONLFormatter(run_id=self.run_id))

        # Plain text file handler (auditor-friendly).
        # `time.gmtime` makes %(asctime)s UTC so the `Z` suffix is accurate.
        self.text_log_path = self.log_dir / f"pipeline_{self.run_id}.log"
        self.text_file = open(self.text_log_path, "a", encoding="utf-8", buffering=1)
        self.text_handler = logging.StreamHandler(self.text_file)
        self.text_handler.setLevel(file_level)
        text_fmt = logging.Formatter("[%(asctime)sZ] [%(levelname)s] %(message)s",
                                    datefmt="%Y-%m-%dT%H:%M:%S")
        text_fmt.converter = time.gmtime
        self.text_handler.setFormatter(text_fmt)

        # Console handler (human-readable, what the user sees)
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
        self.root_logger.addHandler(self.text_handler)
        self.root_logger.addHandler(self.console_handler)
        self.root_logger.setLevel(min(console_level, file_level))

    # ── auditor-friendly text log helpers ────────────────────────────────
    def _write_text(self, line: str) -> None:
        """Write a raw line to the plain-text log (no formatting)."""
        self.text_file.write(line.rstrip("\r\n") + "\n")

    def write_banner(self, command: Sequence[str], config_path: str,
                     stages: Sequence[str]) -> None:
        """Write the audit banner at the top of the .log file."""
        sep = "=" * 80
        self._write_text(sep)
        self._write_text("DashBox-ML Pipeline Run")
        self._write_text(sep)
        self._write_text(f"Run ID:       {self.run_id}")
        self._write_text(f"Started:      {datetime.now(timezone.utc).isoformat()}")
        self._write_text(f"Command:      {' '.join(command)}")
        self._write_text(f"Config:       {config_path}")
        self._write_text(f"Stages:       {', '.join(stages)}")
        self._write_text(f"Git branch:   {_git_branch() or '(unknown)'}")
        self._write_text(f"Git rev:      {_git_rev_short() or '(unknown)'}")
        self._write_text(f"Python:       {sys.version.split()[0]}")
        self._write_text(f"Platform:     {sys.platform}")
        self._write_text(f"CWD:          {os.getcwd()}")
        self._write_text(sep)
        self._write_text("")

    def write_stage_header(self, stage: str, script: str) -> None:
        sep = "─" * 80
        self._write_text("")
        self._write_text(sep)
        self._write_text(f" STAGE: {stage}  →  {script}")
        self._write_text(sep)

    def write_summary(self, success: bool) -> None:
        sep = "=" * 80
        total = time.time() - self._started_at
        passed = sum(1 for s in self._stage_results if s["rc"] == 0)
        failed = sum(1 for s in self._stage_results if s["rc"] != 0)
        self._write_text("")
        self._write_text(sep)
        self._write_text("PIPELINE SUMMARY")
        self._write_text(sep)
        for s in self._stage_results:
            status = "PASS" if s["rc"] == 0 else f"FAIL(rc={s['rc']})"
            self._write_text(
                f"  {s['stage']:<12s}  {status:<14s}  {s['duration']:>7.1f}s")
        self._write_text("")
        self._write_text(f"Total duration:    {total:.1f}s")
        self._write_text(f"Stages run:        {len(self._stage_results)}")
        self._write_text(f"Stages passed:     {passed}")
        self._write_text(f"Stages failed:     {failed}")
        self._write_text(f"Exit code:         {0 if success else 1}")
        self._write_text(f"Finished:          {datetime.now(timezone.utc).isoformat()}")
        self._write_text(f"Log file:          {self.text_log_path}")
        self._write_text(f"JSONL file:        {self.log_path}")
        self._write_text(sep)

    def run_subprocess(self, cmd: Sequence[str], stage: str,
                       cwd: Optional[Path] = None) -> int:
        """Run a subprocess, tee its stdout+stderr to console and text log.

        Returns the subprocess exit code. Each captured line is prefixed
        with a UTC timestamp and the stage name in the text log; on the
        console the raw line is printed (unchanged) so existing TTY UX
        is preserved.

        The child process inherits ``PYTHONUNBUFFERED=1`` so it flushes
        ``print``/``logging`` output line-by-line to the captured pipe
        instead of block-buffering (8 KB+). Without this flag a silent
        long-running stage (e.g. LightGBM with ``verbose=-1``) can cause
        the audit log to appear frozen for minutes even though the child
        is making progress — and on Windows PIPE backpressure can stall
        the child entirely. Costs nothing on stages that already flush.
        """
        start = time.time()
        self.log_event(
            event_type="stage_start",
            message=f"Running stage: {' '.join(cmd)}",
            stage=stage,
        )

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=1,
            universal_newlines=True,
            encoding="utf-8",
            errors="replace",
        )
        try:
            for line in proc.stdout:               # type: ignore[union-attr]
                # Mirror to user TTY (raw)
                sys.stdout.write(line)
                sys.stdout.flush()
                # Persist to text log with timestamp + stage prefix
                ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                self._write_text(f"[{ts}] [{stage}] {line.rstrip()}")
        finally:
            rc = proc.wait()
            duration = time.time() - start

        self._stage_results.append({
            "stage": stage, "rc": rc, "duration": duration,
        })

        if rc != 0:
            self.log_event(
                event_type="stage_failed",
                message=f"Stage failed: {stage} (exit {rc})",
                stage=stage,
                duration_ms=duration * 1000,
                level=logging.ERROR,
            )
        else:
            self.log_event(
                event_type="stage_complete",
                message=f"Stage complete: {stage}",
                stage=stage,
                duration_ms=duration * 1000,
            )
        return rc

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
        self.text_handler.close()
        try:
            self.text_file.close()
        except Exception:
            pass
        self.console_handler.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False
