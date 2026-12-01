"""Unit tests for rot8.logger.OrchestratorLogger."""

from typing import cast
from unittest.mock import MagicMock

import pytest

from rot8.logger import OrchestratorLogger


class TestOrchestratorLogger:
    """Tests for rot8.logger.OrchestratorLogger."""

    @pytest.fixture
    def logger(self) -> OrchestratorLogger:
        """Build an OrchestratorLogger whose output methods are mocked.

        Returns:
            The logger with ``info`` and ``_separator`` replaced by mocks.
        """
        log = OrchestratorLogger("TestOrch")
        log.info = MagicMock()  # type: ignore[method-assign]
        log._separator = MagicMock()  # type: ignore[method-assign]
        return log

    def test_initialization(self) -> None:
        """Store the logger name given at construction."""
        log = OrchestratorLogger("TestOrch")
        assert log.name == "TestOrch"

    def test_init_opt(self, logger: OrchestratorLogger) -> None:
        """Print a separator and a header for an optimisation step."""
        logger.init_opt("step_000_opt")
        cast(MagicMock, logger._separator).assert_called_once()
        assert cast(MagicMock, logger.info).call_count >= 1

    def test_angle_start(self, logger: OrchestratorLogger) -> None:
        """Print a separator when a new angle starts."""
        logger.angle_start(90.0)
        cast(MagicMock, logger._separator).assert_called_once()

    def test_rot8_step(self, logger: OrchestratorLogger) -> None:
        """Log a single line for a rot8 step."""
        logger.rot8_step("step_001_ang_180")
        cast(MagicMock, logger.info).assert_called_once()

    def test_enan_frozen_opt_dihedral(self, logger: OrchestratorLogger) -> None:
        """Log a frozen dihedral optimisation message."""
        logger.enan_frozen_opt("step_001_ang_180", "dihedral")
        cast(MagicMock, logger.info).assert_called_once_with(
            f"{logger.ARROW} [EnAn] Frozen dihedral optimization {logger.SPLIT} step_001_ang_180"
        )

    def test_enan_frozen_opt_atom(self, logger: OrchestratorLogger) -> None:
        """Log a frozen atoms optimisation message."""
        logger.enan_frozen_opt("step_001_ang_180", "atom")
        cast(MagicMock, logger.info).assert_called_once_with(
            f"{logger.ARROW} [EnAn] Frozen atoms optimization {logger.SPLIT} step_001_ang_180"
        )

    def test_enan_ts_opt(self, logger: OrchestratorLogger) -> None:
        """Log a single line for a TS optimisation."""
        logger.enan_ts_opt("step_001_ang_180")
        cast(MagicMock, logger.info).assert_called_once()

    def test_enan_prod_opt(self, logger: OrchestratorLogger) -> None:
        """Log a single line for a product optimisation."""
        logger.enan_prod_opt("step_001_ang_180")
        cast(MagicMock, logger.info).assert_called_once()

    def test_pca_run(self, logger: OrchestratorLogger) -> None:
        """Print a separator and a header for the PCA step."""
        logger.pca_run()
        cast(MagicMock, logger._separator).assert_called_once()
        assert cast(MagicMock, logger.info).call_count >= 1

    def test_success(self, logger: OrchestratorLogger) -> None:
        """Print a separator and a success message."""
        logger.success()
        cast(MagicMock, logger._separator).assert_called_once()
        assert cast(MagicMock, logger.info).call_count >= 1
