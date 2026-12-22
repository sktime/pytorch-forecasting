import pytest


@pytest.fixture(autouse=True)
def disable_mps(monkeypatch):
    """Disable MPS for all tests."""
    monkeypatch.setattr("torch._C._mps_is_available", lambda: False)
