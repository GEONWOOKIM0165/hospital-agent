"""Pick the repository backend once, at startup (``settings.resolved_data_backend``)."""

from __future__ import annotations

import logging

from main.clock import Clock
from main.config import Settings
from main.repository.base import HospitalRepository
from main.repository.memory_repo import InMemoryRepository
from main.repository.supabase_repo import SupabaseRepository

logger = logging.getLogger(__name__)


def build_repository(settings: Settings, clock: Clock) -> HospitalRepository:
    """Supabase when configured (``auto`` + credentials, or ``supabase``), else the in-memory sample hospital.

    An explicitly requested but misconfigured Supabase backend raises ``RepositoryError`` instead
    of silently falling back to fake data.
    """
    backend = settings.resolved_data_backend
    logger.info("repository backend=%s", backend)
    if backend == "supabase":
        return SupabaseRepository.from_settings(settings, clock=clock)
    return InMemoryRepository.from_sample(settings, clock)
