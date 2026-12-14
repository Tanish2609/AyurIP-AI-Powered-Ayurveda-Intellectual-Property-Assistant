"""Test configuration. Must set environment before application imports."""
from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

_TEST_ROOT = Path(tempfile.mkdtemp(prefix="ayurip-tests-"))
_TEST_DB = _TEST_ROOT / "test.db"
_TEST_DATA = _TEST_ROOT / "data"
_TEST_DATA.mkdir(parents=True, exist_ok=True)

os.environ["DATABASE_URL"] = f"sqlite:///{_TEST_DB.as_posix()}"
os.environ["DATA_DIR"] = str(_TEST_DATA)
os.environ["LLM_API_KEY"] = ""
os.environ["PINECONE_API_KEY"] = ""
os.environ["TAVILY_API_KEY"] = ""
os.environ["ENABLE_WEB_SEARCH"] = "true"
os.environ["RERANK_ENABLED"] = "false"
os.environ["MAX_VERIFICATION_RETRIES"] = "2"
os.environ["ENVIRONMENT"] = "test"

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def clean_database():
    from storage.db import engine
    from storage.models import Base

    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    yield
    Base.metadata.drop_all(bind=engine)


def pytest_sessionfinish(session, exitstatus):  # noqa: ARG001
    shutil.rmtree(_TEST_ROOT, ignore_errors=True)
