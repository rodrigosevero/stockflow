"""Calendário de pregões da B3 (pandas_market_calendars, calendário BMF)."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import pandas_market_calendars as mcal

from src import config

_CALENDAR = mcal.get_calendar("BMF")
MARKET_CLOSE = time(config.MARKET_CLOSE_HOUR, config.MARKET_CLOSE_MINUTE)
LOCAL_TZ = ZoneInfo(config.TIMEZONE)


def _schedule(start: date, end: date) -> pd.DataFrame:
    return _CALENDAR.schedule(
        start_date=start.isoformat(), end_date=end.isoformat()
    )


def sessions_between(start: date, end: date) -> list[date]:
    """Pregões no intervalo [start, end]."""
    if end < start:
        return []
    sched = _schedule(start, end)
    return [ts.date() for ts in sched.index]


def is_session(day: date) -> bool:
    return bool(len(_schedule(day, day)))


def next_session(day: date) -> date:
    """Próximo pregão estritamente posterior a ``day``."""
    sched = _schedule(day + timedelta(days=1), day + timedelta(days=30))
    if sched.empty:
        raise ValueError(f"Nenhum pregão encontrado após {day}")
    return sched.index[0].date()


def session_close_utc(day: date) -> datetime:
    """Horário de fechamento do pregão em UTC (None se não for pregão)."""
    sched = _schedule(day, day)
    if sched.empty:
        raise ValueError(f"{day} não é pregão da B3")
    close = sched.iloc[0]["market_close"]
    return close.tz_convert("UTC").to_pydatetime()


def now_local(now: datetime | None = None) -> datetime:
    if now is None:
        return datetime.now(LOCAL_TZ)
    return now.astimezone(LOCAL_TZ) if now.tzinfo else now.replace(tzinfo=LOCAL_TZ)


def last_completed_session(now: datetime | None = None) -> date:
    """Último pregão já encerrado (respeita horário de fechamento)."""
    local = now_local(now)
    today = local.date()
    for day in reversed(sessions_between(today - timedelta(days=20), today)):
        if day < today:
            return day
        if local.time() >= MARKET_CLOSE:
            return day
    raise ValueError("Não foi possível determinar o último pregão encerrado")


def session_open_utc(day: date) -> datetime:
    """Horário de abertura do pregão em UTC."""
    sched = _schedule(day, day)
    if sched.empty:
        raise ValueError(f"{day} não é pregão da B3")
    return sched.iloc[0]["market_open"].tz_convert("UTC").to_pydatetime()
