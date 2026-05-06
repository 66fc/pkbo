"""Cron expression parsing and next-run calculation."""

import logging
from datetime import datetime, timezone
from typing import Optional

from croniter import croniter

logger = logging.getLogger(__name__)


def parse_cron(expression: str) -> dict:
    """Validate and parse a cron expression.

    Returns metadata about the schedule.
    """
    if not croniter.is_valid(expression):
        raise ValueError(f"Invalid cron expression: {expression}")

    # Determine a human-readable description
    parts = expression.strip().split()
    minute, hour, dom, month, dow = parts

    descriptions = []

    if dom == "*" and dow == "*" and month == "*":
        # Daily schedule
        if hour == "*":
            descriptions.append("every hour" if minute == "0" else f"at minute {minute}")
        elif "/" in hour:
            interval = hour.split("/")[1]
            descriptions.append(f"every {interval} hours")
        else:
            descriptions.append(f"daily at {hour}:{minute.zfill(2)}")
    elif dow != "*":
        days = {"0": "Sunday", "1": "Monday", "2": "Tuesday", "3": "Wednesday",
                "4": "Thursday", "5": "Friday", "6": "Saturday", "7": "Sunday"}
        if "-" in dow:
            parts_dow = dow.split("-")
            if len(parts_dow) == 2:
                descriptions.append(f"{days.get(parts_dow[0], '?')} through {days.get(parts_dow[1], '?')}")
        elif "," in dow:
            day_names = [days.get(d.strip(), "?") for d in dow.split(",")]
            descriptions.append(", ".join(day_names))
        else:
            descriptions.append(days.get(dow, dow))
        descriptions.append(f"at {hour}:{minute.zfill(2)}")

    return {
        "expression": expression,
        "description": " ".join(descriptions) if descriptions else expression,
        "next_run": get_next_run(expression),
    }


def get_next_run(expression: str, base_time: Optional[datetime] = None) -> datetime:
    """Calculate the next run time from a cron expression."""
    if base_time is None:
        base_time = datetime.now(timezone.utc)

    iter = croniter(expression, base_time)
    return iter.get_next(datetime)


def is_due(expression: str, last_run: datetime) -> bool:
    """Check if a cron job is due to run.

    Returns True if the next scheduled run time is in the past.
    """
    try:
        iter = croniter(expression, last_run)
        next_run = iter.get_next(datetime)
        return next_run <= datetime.now(timezone.utc)
    except Exception:
        return False
