"""The lawn's local clock — the one place calendar dates are derived.

Todoist due dates, planting windows and "is it too early for
pre-emergent?" are all *local calendar* questions. Deriving "today"
from UTC made every evening run (after 8 pm EDT / 7 pm EST) a day
ahead: tasks due today showed as overdue, and the planner was told
`<today>` was tomorrow (issue #91).

Rule of thumb:

- **Calendar dates** ("what day is it at the lawn?") come from
  `local_today`.
- **Instants** (log timestamps, `tasklog.taken_at`, snapshot
  `fetched_at`) stay UTC. `local_now` is the exception for instants a
  model reads as "the present", so the date it sees is the lawn's.
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo

if TYPE_CHECKING:
    from lawn_agents.config import LocationConfig


def local_now(location: LocationConfig, *, at: datetime | None = None) -> datetime:
    """Return the current instant in the lawn's timezone (tz-aware).

    Args:
        location: Configured location; its `timezone` is an IANA name.
        at: Instant to convert instead of the wall clock (tests). Must
            be tz-aware.

    Returns:
        An aware `datetime` in the location's timezone.
    """
    instant = at if at is not None else datetime.now(UTC)
    return instant.astimezone(ZoneInfo(location.timezone))


def local_today(location: LocationConfig, *, at: datetime | None = None) -> date:
    """Return today's calendar date at the lawn.

    Args:
        location: Configured location; its `timezone` is an IANA name.
        at: Instant to evaluate instead of the wall clock (tests).

    Returns:
        The local calendar date.
    """
    return local_now(location, at=at).date()
