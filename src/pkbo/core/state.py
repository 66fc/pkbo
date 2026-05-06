"""ProcessingState: tracks which files have been processed and their content hashes.

Enables incremental processing - only new or modified files are re-processed.
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from pkbo.utils.constants import DEFAULT_STATE_FILE

logger = logging.getLogger(__name__)


class ProcessingState:
    """Tracks processing state for incremental pipeline runs.

    Stores a JSON file mapping file_path -> {hash, last_processed, stages_completed}.
    Uses atomic writes (write temp + rename) to prevent corruption.
    """

    def __init__(self, kb_path: Path):
        self.state_path = kb_path / DEFAULT_STATE_FILE
        self._data: dict[str, Any] = {}
        self._loaded = False

    def _load(self) -> None:
        """Load state from disk, or initialize empty state."""
        if self._loaded:
            return
        if self.state_path.exists():
            try:
                raw = self.state_path.read_text(encoding="utf-8")
                self._data = json.loads(raw)
                logger.debug("Loaded processing state: %d entries", len(self._data.get("entries", {})))
            except (json.JSONDecodeError, IOError):
                logger.warning("Corrupt state file, starting fresh")
                self._data = {"entries": {}, "last_full_scan": None}
        else:
            self._data = {"entries": {}, "last_full_scan": None}
        self._loaded = True

    def needs_processing(
        self,
        relative_path: str,
        content_hash: str,
        enabled_stages: list[str],
    ) -> list[str]:
        """Return the list of stages that need to run for this entry.

        Returns empty list if fully up-to-date.
        Returns enabled_stages if new or modified.
        Returns missing stages if partially processed.
        """
        self._load()
        entries = self._data.get("entries", {})
        entry_state = entries.get(str(relative_path))

        if entry_state is None:
            return enabled_stages  # New file

        if entry_state.get("hash") != content_hash:
            return enabled_stages  # Modified

        # Same hash - check which stages are missing
        completed = set(entry_state.get("stages_completed", []))
        missing = [s for s in enabled_stages if s not in completed]
        return missing

    def mark_processed(
        self, relative_path: str, content_hash: str, stages_completed: list[str]
    ) -> None:
        """Mark an entry as processed with the given stages."""
        self._load()
        entries = self._data.setdefault("entries", {})
        entries[str(relative_path)] = {
            "hash": content_hash,
            "last_processed": datetime.now(timezone.utc).isoformat(),
            "stages_completed": stages_completed,
        }

    def flush(self) -> None:
        """Write state to disk atomically."""
        self._load()
        tmp_path = self.state_path.with_suffix(self.state_path.suffix + ".tmp")
        try:
            tmp_path.write_text(json.dumps(self._data, indent=2, ensure_ascii=False), encoding="utf-8")
            tmp_path.replace(self.state_path)
            logger.debug("State flushed: %d entries", len(self._data.get("entries", {})))
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink()
            raise

    def mark_full_scan(self) -> None:
        """Record the timestamp of a full pipeline scan."""
        self._load()
        self._data["last_full_scan"] = datetime.now(timezone.utc).isoformat()
        self.flush()

    def get_entry_state(self, relative_path: str) -> Optional[dict[str, Any]]:
        """Get the stored state for a single entry."""
        self._load()
        return self._data.get("entries", {}).get(str(relative_path))

    def total_tracked(self) -> int:
        """Number of entries in the state file."""
        self._load()
        return len(self._data.get("entries", {}))

    def clear(self) -> None:
        """Reset all state (for --full reprocessing)."""
        self._data = {"entries": {}, "last_full_scan": None}
        if self.state_path.exists():
            self.state_path.unlink()
