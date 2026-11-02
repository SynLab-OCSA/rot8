from unittest.mock import MagicMock

import pytest


class TestOrchestratorLogger:
    @pytest.fixture
    def logger(self):
        from rot8.logger import OrchestratorLogger
        log = OrchestratorLogger("TestOrch")
        log.info = MagicMock()
        log._separator = MagicMock()
        return log

    def test_initialization(self):
        from rot8.logger import OrchestratorLogger
        log = OrchestratorLogger("TestOrch")
        assert log.name == "TestOrch"

    def test_init_opt(self, logger):
        logger.init_opt("step_000_opt")
        logger._separator.assert_called_once()
        assert logger.info.call_count >= 1

    def test_angle_start(self, logger):
        logger.angle_start(90.0)
        logger._separator.assert_called_once()

    def test_rot8_step(self, logger):
        logger.rot8_step("step_001_ang_180")
        logger.info.assert_called_once()

    def test_enan_frozen_opt_dihedral(self, logger):
        logger.enan_frozen_opt("step_001_ang_180", "dihedral")
        logger.info.assert_called_once_with(
            f"{logger.ARROW} [EnAn] Frozen dihedral optimization {logger.SPLIT} step_001_ang_180"
        )

    def test_enan_frozen_opt_atom(self, logger):
        logger.enan_frozen_opt("step_001_ang_180", "atom")
        logger.info.assert_called_once_with(
            f"{logger.ARROW} [EnAn] Frozen atoms optimization {logger.SPLIT} step_001_ang_180"
        )

    def test_enan_ts_opt(self, logger):
        logger.enan_ts_opt("step_001_ang_180")
        logger.info.assert_called_once()

    def test_enan_prod_opt(self, logger):
        logger.enan_prod_opt("step_001_ang_180")
        logger.info.assert_called_once()

    def test_pca_run(self, logger):
        logger.pca_run()
        logger._separator.assert_called_once()
        assert logger.info.call_count >= 1

    def test_success(self, logger):
        logger.success()
        logger._separator.assert_called_once()
        assert logger.info.call_count >= 1
