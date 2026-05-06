"""Background daemon for scheduled task execution."""

import asyncio
import json
import logging
import os
import signal
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from pkbo.core.config import Settings
from pkbo.scheduler.cron import get_next_run, parse_cron
from pkbo.scheduler.jobs import JobRunner

logger = logging.getLogger(__name__)


class SchedulerDaemon:
    """Background process that runs scheduled pipeline jobs.

    Supports:
    - PID file for start/stop management
    - Signal handling for graceful shutdown
    - Cron-based job scheduling
    - Watchdog-based file change detection (optional)
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self.runner = JobRunner(settings)
        self._running = False
        self._pid_file = settings.kb_path / ".pkbo_daemon.pid"

    @property
    def is_running(self) -> bool:
        """Check if the daemon PID file exists and process is alive."""
        if not self._pid_file.exists():
            return False
        try:
            pid = int(self._pid_file.read_text().strip())
            if os.name == "nt":  # Windows
                import ctypes
                kernel32 = ctypes.windll.kernel32
                handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
                if handle:
                    kernel32.CloseHandle(handle)
                    return True
                return False
            else:
                os.kill(pid, 0)
                return True
        except (ValueError, OSError):
            self._pid_file.unlink(missing_ok=True)
            return False

    def start(self) -> None:
        """Start the daemon."""
        if self.is_running:
            logger.warning("Daemon is already running")
            return

        self._write_pid()
        logger.info("Scheduler daemon started (PID: %d)", os.getpid())

        self._running = True
        self._register_signal_handlers()

        if not self.settings.schedule:
            logger.info("No schedule entries configured. Using file watcher mode.")
            asyncio.run(self._run_watchdog_async())
        else:
            asyncio.run(self._run_scheduler_async())

    def stop(self) -> None:
        """Stop a running daemon."""
        if not self.is_running:
            logger.info("Daemon is not running")
            return

        try:
            pid = int(self._pid_file.read_text().strip())
            if os.name == "nt":
                import ctypes
                kernel32 = ctypes.windll.kernel32
                handle = kernel32.OpenProcess(0x0001, False, pid)  # PROCESS_TERMINATE
                if handle:
                    kernel32.TerminateProcess(handle, 0)
                    kernel32.CloseHandle(handle)
            else:
                os.kill(pid, signal.SIGTERM)
            logger.info("Daemon stopped (PID: %d)", pid)
        except Exception as e:
            logger.warning("Failed to stop daemon: %s", e)
        finally:
            self._pid_file.unlink(missing_ok=True)

    def status(self) -> dict:
        """Return daemon status information."""
        running = self.is_running
        result = {
            "running": running,
            "pid_file": str(self._pid_file),
        }
        if running:
            result["pid"] = int(self._pid_file.read_text().strip())
        if self.settings.schedule:
            result["schedule"] = [
                parse_cron(s.cron) for s in self.settings.schedule
            ]
        return result

    def _write_pid(self) -> None:
        """Write PID file."""
        self._pid_file.write_text(str(os.getpid()))

    def _register_signal_handlers(self) -> None:
        """Register signal handlers for graceful shutdown."""
        if os.name != "nt":
            for sig in (signal.SIGTERM, signal.SIGINT):
                signal.signal(sig, self._handle_shutdown)

    def _handle_shutdown(self, signum, frame) -> None:
        """Handle shutdown signal."""
        logger.info("Received signal %d, shutting down...", signum)
        self._running = False
        self._pid_file.unlink(missing_ok=True)

    async def _run_scheduler_async(self) -> None:
        """Main scheduler loop (async)."""
        logger.info("Scheduler started with %d job(s)", len(self.settings.schedule))

        # Track last run times per job
        last_runs: dict[str, datetime] = {}

        while self._running:
            now = datetime.now(timezone.utc)

            for entry in self.settings.schedule:
                try:
                    last_run = last_runs.get(entry.job, now)
                    from pkbo.scheduler.cron import is_due

                    if is_due(entry.cron, last_run):
                        logger.info("Running scheduled job: %s", entry.job)
                        job_fn = self.runner.get(entry.job)
                        if job_fn:
                            result = await job_fn()
                            logger.info(
                                "Job '%s' completed: success=%s, message=%s",
                                entry.job, result.success, result.message,
                            )
                        last_runs[entry.job] = now
                except Exception as e:
                    logger.error("Scheduler error for job '%s': %s", entry.job, e)

            await asyncio.sleep(30)

        logger.info("Scheduler stopped")

    async def _run_watchdog_async(self) -> None:
        """Run in file-watcher mode: process new/modified files as they appear."""
        try:
            from watchdog.observers import Observer
            from watchdog.events import FileSystemEventHandler
        except ImportError:
            logger.error("watchdog not installed. Install with: pip install watchdog")
            self._running = False
            return

        loop = asyncio.get_running_loop()

        class KBEventHandler(FileSystemEventHandler):
            def __init__(self, runner: JobRunner):
                self.runner = runner
                self._last_run = datetime.now(timezone.utc)
                self._cooldown = 10  # seconds between processing batches

            def on_modified(self, event):
                if event.is_directory or not event.src_path.endswith(".md"):
                    return
                now = datetime.now(timezone.utc)
                if (now - self._last_run).total_seconds() > self._cooldown:
                    logger.info("Change detected: %s", event.src_path)
                    loop.call_soon_threadsafe(
                        lambda: asyncio.create_task(self.runner.classify_incoming())
                    )
                    self._last_run = now

        observer = Observer()
        event_handler = KBEventHandler(self.runner)
        observer.schedule(event_handler, str(self.settings.kb_path), recursive=True)
        observer.start()

        logger.info("File watcher started on: %s", self.settings.kb_path)

        try:
            while self._running:
                await asyncio.sleep(1)
        except KeyboardInterrupt:
            pass
        finally:
            observer.stop()
            observer.join()

        logger.info("File watcher stopped")
