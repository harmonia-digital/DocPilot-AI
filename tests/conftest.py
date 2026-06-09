"""
pytest configuration and shared fixtures for DocPilot AI test suite.
"""

import os

import pytest


def pytest_configure(config):
    """Set test-safe environment variables before any imports."""
    os.environ.setdefault("OPENAI_API_KEY", "sk-test-placeholder-for-unit-tests")
    os.environ.setdefault("OPENAI_MODEL", "gpt-4o")
    os.environ.setdefault("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    os.environ.setdefault("APP_ENV", "development")
    os.environ.setdefault("LOG_LEVEL", "WARNING")
