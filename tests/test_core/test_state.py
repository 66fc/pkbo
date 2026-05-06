"""Tests for ProcessingState incremental tracking."""

import json

from pkbo.core.state import ProcessingState


class TestProcessingState:
    def test_new_file_needs_all_stages(self, temp_kb_path):
        state = ProcessingState(temp_kb_path)
        stages = ["classify", "embed", "summarize"]
        result = state.needs_processing("new_file.md", "hash123", stages)
        assert result == stages

    def test_modified_file_needs_all_stages(self, temp_kb_path):
        state = ProcessingState(temp_kb_path)
        stages = ["classify", "embed"]
        state.mark_processed("file.md", "hash_old", stages)
        state.flush()

        result = state.needs_processing("file.md", "hash_new", stages)
        assert result == stages

    def test_same_hash_partial_stages(self, temp_kb_path):
        state = ProcessingState(temp_kb_path)
        all_stages = ["classify", "embed", "summarize", "link"]
        state.mark_processed("file.md", "hash_same", ["classify", "embed"])
        state.flush()

        missing = state.needs_processing("file.md", "hash_same", all_stages)
        assert missing == ["summarize", "link"]

    def test_same_hash_all_stages_complete(self, temp_kb_path):
        state = ProcessingState(temp_kb_path)
        stages = ["classify", "embed"]
        state.mark_processed("file.md", "hash_same", stages)
        state.flush()

        result = state.needs_processing("file.md", "hash_same", stages)
        assert result == []

    def test_mark_processed_and_flush(self, temp_kb_path):
        state = ProcessingState(temp_kb_path)
        state.mark_processed("note1.md", "hash_abc", ["classify", "summarize"])
        state.flush()

        assert state.total_tracked() == 1
        entry = state.get_entry_state("note1.md")
        assert entry["hash"] == "hash_abc"
        assert set(entry["stages_completed"]) == {"classify", "summarize"}

    def test_persists_across_instances(self, temp_kb_path):
        state1 = ProcessingState(temp_kb_path)
        state1.mark_processed("persist.md", "hash_xyz", ["classify"])
        state1.flush()

        state2 = ProcessingState(temp_kb_path)
        assert state2.total_tracked() == 1
        assert state2.get_entry_state("persist.md")["hash"] == "hash_xyz"

    def test_mark_full_scan(self, temp_kb_path):
        state = ProcessingState(temp_kb_path)
        state.mark_full_scan()
        entry = state.get_entry_state("nonexistent.md")
        assert entry is None

    def test_clear_resets_state(self, temp_kb_path):
        state = ProcessingState(temp_kb_path)
        state.mark_processed("file.md", "hash", ["classify"])
        state.flush()
        assert state.total_tracked() == 1

        state.clear()
        assert state.total_tracked() == 0
