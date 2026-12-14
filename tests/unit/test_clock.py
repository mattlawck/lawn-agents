"""Calendar dates come from the lawn's timezone, not UTC (issue #91).

From 8 pm EDT (7 pm EST) to midnight the UTC date is already tomorrow.
Before the fix, a task due today showed as overdue in that window and
the planner was told `<today>` was tomorrow.
"""

from __future__ import annotations

import io
from datetime import UTC, date, datetime, timedelta
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo

import pytest
from pydantic import ValidationError

from lawn_agents import clock, orchestrator, planner, todoist
from lawn_agents.config import LocationConfig, Settings
from lawn_agents.models import CalendarItem, Conditions, GeneralCategory, Recommendation
from lawn_agents.notify import ConsoleSink

if TYPE_CHECKING:
    from pathlib import Path

NY = ZoneInfo("America/New_York")
# 21:00 EDT on 2026-10-21 is 01:00 UTC on 10-22.
EVENING_EDT = datetime(2026, 10, 22, 1, 0, tzinfo=UTC)
# 00:30 EDT on 2026-10-22 is 04:30 UTC.
AFTER_MIDNIGHT_EDT = datetime(2026, 10, 22, 4, 30, tzinfo=UTC)
# 19:30 EST on 2026-12-14 is 00:30 UTC on 12-15 (the 7 pm EST edge).
EVENING_EST = datetime(2026, 12, 15, 0, 30, tzinfo=UTC)


@pytest.fixture
def settings(config_yaml_path: Path) -> Settings:
    return Settings.load(config_yaml_path)


@pytest.fixture
def location(settings: Settings) -> LocationConfig:
    return settings.app.location


class TestLocalToday:
    def test_evening_edt_is_still_today(self, location: LocationConfig) -> None:
        assert clock.local_today(location, at=EVENING_EDT) == date(2026, 10, 21)

    def test_after_local_midnight_is_tomorrow(self, location: LocationConfig) -> None:
        assert clock.local_today(location, at=AFTER_MIDNIGHT_EDT) == date(2026, 10, 22)

    def test_evening_est_is_still_today(self, location: LocationConfig) -> None:
        assert clock.local_today(location, at=EVENING_EST) == date(2026, 12, 14)

    def test_local_now_is_aware_in_the_lawns_zone(self, location: LocationConfig) -> None:
        now = clock.local_now(location, at=EVENING_EDT)
        assert now.utcoffset() == timedelta(hours=-4)
        assert now == EVENING_EDT  # same instant, different wall clock

    def test_honours_a_non_default_zone(self, location: LocationConfig) -> None:
        pacific = location.model_copy(update={"timezone": "America/Los_Angeles"})
        # 01:00 UTC 10-22 is 18:00 PDT 10-21; 08:00 UTC is 01:00 PDT 10-22.
        assert clock.local_today(pacific, at=EVENING_EDT) == date(2026, 10, 21)
        assert clock.local_today(pacific, at=datetime(2026, 10, 22, 8, 0, tzinfo=UTC)) == date(
            2026, 10, 22
        )


class TestOverdueAtNight:
    """The issue's acceptance case, end to end through `Task.is_overdue`."""

    def _due_on(self, d: date) -> todoist.Task:
        return todoist.Task("a", "x", "", d, (), None, None)

    def test_due_today_is_not_overdue_at_9pm_edt(self, location: LocationConfig) -> None:
        today = clock.local_today(location, at=EVENING_EDT)
        assert self._due_on(date(2026, 10, 21)).is_overdue(today) is False

    def test_it_is_overdue_after_local_midnight(self, location: LocationConfig) -> None:
        today = clock.local_today(location, at=AFTER_MIDNIGHT_EDT)
        assert self._due_on(date(2026, 10, 21)).is_overdue(today) is True


class TestTimezoneConfig:
    def test_defaults_to_new_york(self, location: LocationConfig) -> None:
        assert location.timezone == "America/New_York"

    @pytest.mark.parametrize("bad", ["Mars/Olympus_Mons", "EDT-ish", ""])
    def test_rejects_unknown_zones(self, location: LocationConfig, bad: str) -> None:
        with pytest.raises(ValidationError, match="timezone"):
            LocationConfig.model_validate({**location.model_dump(), "timezone": bad})


class TestWiring:
    def test_conditions_as_of_is_local(
        self, settings: Settings, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        real = clock.local_now
        monkeypatch.setattr(clock, "local_now", lambda loc, **_kw: real(loc, at=EVENING_EDT))
        cond = orchestrator.fetch_conditions(
            settings.app, lambda _c: None, lambda _c: None, lambda _c: None
        )
        assert cond.as_of.date() == date(2026, 10, 21)

    def test_planner_today_matches_as_of(self, settings: Settings) -> None:
        cond = Conditions(as_of=EVENING_EDT.astimezone(NY))
        prompt = planner._planner_user_prompt(
            "month",
            "October 2026",
            cond,
            [],
            settings.app.knowledge.source_tiers,
            settings.app.climate,
        )
        assert "<today>2026-10-21</today>" in prompt

    def test_console_heading_uses_local_today(
        self, location: LocationConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 32 days past local today is beyond the 31-day horizon; measured
        # from a day-ahead UTC date it would wrongly read as "This month".
        local = date(2026, 10, 21)
        monkeypatch.setattr(clock, "local_today", lambda *_a, **_kw: local)
        item = CalendarItem(
            action="Overseed", category=GeneralCategory.GENERAL, earliest=local + timedelta(days=32)
        )
        rec = Recommendation(headline="h", conditions_summary="", monthly_actions=[item])
        buf = io.StringIO()
        ConsoleSink(file=buf, location=location).emit(rec)
        assert "Planned schedule" in buf.getvalue()
