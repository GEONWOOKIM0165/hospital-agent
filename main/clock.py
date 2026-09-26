"""Injectable clock so date logic (\"내일\", \"다음 주 화요일\", future-only slots) is testable."""

from __future__ import annotations

from datetime import date, datetime
from typing import Protocol
from zoneinfo import ZoneInfo


class Clock(Protocol):
    tz: ZoneInfo

    def now(self) -> datetime: ...

    def today(self) -> date: ...


class SystemClock:
    def __init__(self, tz: str = "Asia/Seoul") -> None:
        self.tz = ZoneInfo(tz)

    def now(self) -> datetime:
        return datetime.now(self.tz)

    def today(self) -> date:
        return self.now().date()


class FrozenClock:
    """A clock pinned to one instant (tests, offline evaluation)."""

    def __init__(self, at: datetime | str, tz: str = "Asia/Seoul") -> None:
        self.tz = ZoneInfo(tz)
        moment = datetime.fromisoformat(at) if isinstance(at, str) else at
        self._now = moment if moment.tzinfo else moment.replace(tzinfo=self.tz)

    def now(self) -> datetime:
        return self._now

    def today(self) -> date:
        return self._now.date()
