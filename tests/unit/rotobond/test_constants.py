"""Tests for rotobond.utils.constants."""

import os

import pytest

from rotobond.utils.constants import EV_TO_KCAL


class TestConstants:
    """Tests for the module-level constants."""

    def test_ev_to_kcal_value(self) -> None:
        """Use the expected eV to kcal/mol conversion factor."""
        assert EV_TO_KCAL == 23.06054194532934

    def test_debug_matches_env(self) -> None:
        """Derive ``DEBUG`` from the ``DEBUG`` environment variable."""
        expected = bool(os.getenv("DEBUG"))
        from rotobond.utils.constants import DEBUG
        assert DEBUG is expected

    def test_debug_from_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Set ``DEBUG`` to True when the environment variable is set."""
        monkeypatch.setenv("DEBUG", "1")
        import importlib

        import rotobond.utils.constants as c
        importlib.reload(c)
        assert c.DEBUG is True
        monkeypatch.delenv("DEBUG", raising=False)
        importlib.reload(c)

    def test_debug_false_when_unset(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Set ``DEBUG`` to False when the environment variable is unset."""
        monkeypatch.delenv("DEBUG", raising=False)
        import importlib

        import rotobond.utils.constants as c
        importlib.reload(c)
        assert c.DEBUG is False
        importlib.reload(c)
