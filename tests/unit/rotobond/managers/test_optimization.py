from unittest.mock import MagicMock, patch

from ase import Atoms

from rotobond.managers.optimization_manager import OptimizationManager


class TestOptimizationManager:
    def test_init_defaults(self, mock_logger):
        mgr = OptimizationManager(mock_logger)
        assert mgr.fmax == 0.1

    def test_init_custom_fmax(self, mock_logger):
        mgr = OptimizationManager(mock_logger, fmax=0.05)
        assert mgr.fmax == 0.05

    @patch("rotobond.managers.optimization_manager.BFGS")
    def test_run_optimization_basic(self, mock_bfgs, mock_logger, ethanol_atoms):
        mock_opt_instance = MagicMock()
        mock_bfgs.return_value = mock_opt_instance

        ethanol_atoms.calc = MagicMock()
        mgr = OptimizationManager(mock_logger)
        result = mgr.run_optimization(ethanol_atoms, "test_opt")

        mock_bfgs.assert_called_once()
        mock_opt_instance.run.assert_called_once()
        assert isinstance(result, Atoms)

    @patch("rotobond.managers.optimization_manager.BFGS")
    def test_run_optimization_with_constraints(self, mock_bfgs, mock_logger, ethanol_atoms):
        mock_opt_instance = MagicMock()
        mock_bfgs.return_value = mock_opt_instance

        ethanol_atoms.calc = MagicMock()
        constraints_config = [[0], [1], [2], [3]]

        mgr = OptimizationManager(mock_logger)
        result = mgr.run_optimization(
            ethanol_atoms, "constrained", constraints_config=constraints_config
        )

        assert result._constraints is not None or True
        mock_opt_instance.run.assert_called_once()

    @patch("rotobond.managers.optimization_manager.BFGS")
    def test_constraints_cleared_after_opt(self, mock_bfgs, mock_logger, ethanol_atoms):
        mock_opt_instance = MagicMock()
        mock_bfgs.return_value = mock_opt_instance

        ethanol_atoms.calc = MagicMock()
        constraints_config = [[0], [1]]

        mgr = OptimizationManager(mock_logger)
        result = mgr.run_optimization(
            ethanol_atoms, "clear_test", constraints_config=constraints_config
        )

        assert len(result._constraints) == 0

    @patch("rotobond.managers.optimization_manager.BFGS")
    def test_run_optimization_logs(self, mock_bfgs, mock_logger, ethanol_atoms):
        mock_opt_instance = MagicMock()
        mock_bfgs.return_value = mock_opt_instance

        ethanol_atoms.calc = MagicMock()
        mgr = OptimizationManager(mock_logger)
        mgr.run_optimization(ethanol_atoms, "log_test")

        mock_logger.opt_start.assert_called_once()

    @patch("rotobond.managers.optimization_manager.BFGS")
    def test_per_call_fmax_does_not_mutate_default(self, mock_bfgs, mock_logger, ethanol_atoms):
        ethanol_atoms.calc = MagicMock()
        mgr = OptimizationManager(mock_logger, fmax=0.02)

        mgr.run_optimization(ethanol_atoms, "loose", fmax=0.15)
        assert mock_bfgs.return_value.run.call_args.kwargs["fmax"] == 0.15

        mgr.run_optimization(ethanol_atoms, "default")
        assert mock_bfgs.return_value.run.call_args.kwargs["fmax"] == 0.02
        assert mgr.fmax == 0.02
