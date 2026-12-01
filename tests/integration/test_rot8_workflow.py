"""Integration tests for the rotobond NEB/GSM workflow."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from ase import Atoms

from rotobond.core.workflow import Rot8Workflow
from rotobond.managers.config import WorkflowSettings


class TestRot8Workflow:
    """Tests for rotobond.core.workflow.Rot8Workflow.run."""

    @pytest.fixture
    def settings(self) -> WorkflowSettings:
        """Build workflow settings for a four-image NEB rotation.

        Returns:
            Settings for a 180 degree rotation with the aimnet engine.
        """
        return WorkflowSettings(
            dihedral_indices=[0, 1, 2, 3],
            angle=180.0,
            n_images=4,
            charge=0,
            mult=1,
            method="aimnet2_wb97m_d3_0.pt",
            fmax=0.05,
            fmax_ci=0.15,
            fmax_prerelax=0.50,
            engine="aimnet",
            extend=False,
        )

    @patch("rotobond.core.workflow.convert_to_single_point", side_effect=lambda x: x)
    @patch("rotobond.core.workflow.get_ase_calculator")
    @patch("rotobond.core.workflow.OptimizationManager")
    @patch("rotobond.core.workflow.NEBManager")
    @patch("rotobond.core.workflow.get_topology_constraints")
    @patch("rotobond.core.workflow.get_moving_fragment")
    @patch("rotobond.core.workflow.os.makedirs")
    def test_run_success(
        self,
        mock_makedirs: MagicMock,
        mock_moving: MagicMock,
        mock_topology: MagicMock,
        mock_neb_mgr_cls: MagicMock,
        mock_opt_mgr_cls: MagicMock,
        mock_get_calc: MagicMock,
        mock_convert: MagicMock,
        mock_logger: MagicMock,
        h2o_atoms: Atoms,
        settings: WorkflowSettings,
        tmp_path: Path,
    ) -> None:
        """Return the TS geometry, energy and product of a successful NEB run."""
        mock_moving.return_value = [1, 2]
        mock_topology.return_value = [[1], [2]]

        mock_opt_mgr = MagicMock()
        mock_opt_mgr.run_optimization.side_effect = lambda *args, **kw: args[0]
        mock_opt_mgr_cls.return_value = mock_opt_mgr

        mock_neb_mgr = MagicMock()
        mock_neb_mgr.create_optimized_neb_images.return_value = [
            h2o_atoms.copy() for _ in range(6)
        ]
        mock_neb_mgr.run_neb.return_value = (
            [h2o_atoms.copy() for _ in range(6)],
            3,
            -90.0,
        )
        mock_neb_mgr.save_transition_state.return_value = h2o_atoms
        mock_neb_mgr_cls.return_value = mock_neb_mgr

        h2o_atoms.calc = MagicMock()

        workflow = Rot8Workflow(
            h2o_atoms, settings, mock_logger, work_dir=str(tmp_path)
        )

        ts_geom, energy, prod = workflow.run()

        assert ts_geom is not None
        assert energy == -90.0
        assert prod is not None

        mock_opt_mgr.run_optimization.assert_called()
        mock_neb_mgr.run_neb.assert_called_once()
        mock_neb_mgr.save_transition_state.assert_called_once()

    @patch("rotobond.core.workflow.convert_to_single_point", side_effect=lambda x: x)
    @patch("rotobond.core.workflow.get_ase_calculator")
    @patch("rotobond.core.workflow.OptimizationManager")
    @patch("rotobond.core.workflow.NEBManager")
    @patch("rotobond.core.workflow.get_topology_constraints")
    @patch("rotobond.core.workflow.get_moving_fragment")
    @patch("rotobond.core.workflow.os.makedirs")
    def test_run_neb_failure_propagates(
        self,
        mock_makedirs: MagicMock,
        mock_moving: MagicMock,
        mock_topology: MagicMock,
        mock_neb_mgr_cls: MagicMock,
        mock_opt_mgr_cls: MagicMock,
        mock_get_calc: MagicMock,
        mock_convert: MagicMock,
        mock_logger: MagicMock,
        h2o_atoms: Atoms,
        settings: WorkflowSettings,
        tmp_path: Path,
    ) -> None:
        """Wrap a NEB failure in a RuntimeError."""
        mock_moving.return_value = [1, 2]
        mock_topology.return_value = [[1], [2]]

        mock_opt_mgr = MagicMock()
        mock_opt_mgr.run_optimization.side_effect = lambda *args, **kw: args[0]
        mock_opt_mgr_cls.return_value = mock_opt_mgr

        mock_neb_mgr = MagicMock()
        mock_neb_mgr.create_optimized_neb_images.return_value = [
            h2o_atoms.copy() for _ in range(6)
        ]
        mock_neb_mgr.run_neb.side_effect = RuntimeError("NEB explosion")
        mock_neb_mgr_cls.return_value = mock_neb_mgr

        h2o_atoms.calc = MagicMock()

        workflow = Rot8Workflow(
            h2o_atoms, settings, mock_logger, work_dir=str(tmp_path)
        )

        with pytest.raises(RuntimeError, match="Rot8 NEB Path failed."):
            workflow.run()

    @patch("rotobond.core.workflow.convert_to_single_point", side_effect=lambda x: x)
    @patch("rotobond.core.workflow.get_ase_calculator")
    @patch("rotobond.core.workflow.OptimizationManager")
    @patch("rotobond.core.workflow.NEBManager")
    @patch("rotobond.core.workflow._run_gsm")
    def test_run_gsm_skips_scan(
        self,
        mock_run_gsm: MagicMock,
        mock_neb_mgr_cls: MagicMock,
        mock_opt_mgr_cls: MagicMock,
        mock_get_calc: MagicMock,
        mock_convert: MagicMock,
        mock_logger: MagicMock,
        h2o_atoms: Atoms,
        settings: WorkflowSettings,
        tmp_path: Path,
    ) -> None:
        """Use GSM instead of the NEB scan and write the TS and product files."""
        mock_opt_mgr_cls.return_value.run_optimization.side_effect = lambda *args, **kw: args[0]
        ts, prod = h2o_atoms.copy(), h2o_atoms.copy()
        ts.calc = MagicMock(get_potential_energy=MagicMock(return_value=-42.0))
        mock_run_gsm.return_value = (ts, prod)
        settings.path_method = "gsm"
        h2o_atoms.calc = MagicMock()

        _, energy, _ = Rot8Workflow(h2o_atoms, settings, mock_logger, work_dir=str(tmp_path)).run()

        assert energy == -42.0
        mock_run_gsm.assert_called_once()
        mock_neb_mgr_cls.return_value.create_optimized_neb_images.assert_not_called()
        assert (tmp_path / "ts_opt.xyz").exists() and (tmp_path / "product_opt.xyz").exists()
