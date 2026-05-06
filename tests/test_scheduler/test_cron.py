"""Tests for cron expression parsing and scheduling."""

from datetime import datetime, timezone

import pytest

from pkbo.scheduler.cron import parse_cron, get_next_run, is_due


class TestParseCron:
    def test_valid_daily_cron(self):
        result = parse_cron("0 2 * * *")
        assert result["expression"] == "0 2 * * *"
        assert "daily" in result["description"].lower() or "02:00" in result["description"]
        assert isinstance(result["next_run"], datetime)

    def test_valid_hourly_cron(self):
        result = parse_cron("0 * * * *")
        assert "hour" in result["description"].lower()

    def test_invalid_cron_raises(self):
        with pytest.raises(ValueError):
            parse_cron("invalid cron string")

    def test_weekday_cron(self):
        result = parse_cron("0 9 * * 1-5")
        assert "Monday" in result["description"] or "Friday" in result["description"]


class TestGetNextRun:
    def test_next_run_is_future(self):
        base = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        next_run = get_next_run("0 2 * * *", base_time=base)
        assert next_run > base

    def test_daily_next_run(self):
        base = datetime(2026, 4, 1, 0, 0, 0, tzinfo=timezone.utc)
        next_run = get_next_run("0 14 * * *", base_time=base)
        assert next_run.hour == 14
        assert next_run.minute == 0
        assert next_run.day == 1  # same day


class TestIsDue:
    def test_not_due_if_next_run_in_future(self):
        # "0 0 1 1 *" runs once a year on Jan 1 - unlikely to be due now
        assert not is_due("0 0 1 1 *", datetime(2026, 1, 1, 0, 0, 1, tzinfo=timezone.utc))

    def test_is_due_handles_invalid(self):
        assert not is_due("invalid", datetime.now(timezone.utc))
