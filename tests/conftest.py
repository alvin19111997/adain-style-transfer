from collections.abc import Iterator

import pytest

from adain.config import get_settings


@pytest.fixture(autouse=True)
def _isolate_settings(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("ADAIN_ENVIRONMENT", "test")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
