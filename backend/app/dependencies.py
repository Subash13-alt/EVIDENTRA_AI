"""FastAPI dependency providers for EVIDENTRA AI."""
from __future__ import annotations

from functools import lru_cache

from app.config import Settings, get_settings
from services.database_service import DatabaseService
from services.file_service import FileService
from services.report_service import ReportService


@lru_cache
def get_db_service() -> DatabaseService:
    return DatabaseService(get_settings())


@lru_cache
def get_file_service() -> FileService:
    return FileService(get_settings())


@lru_cache
def get_report_service() -> ReportService:
    return ReportService(get_settings())
