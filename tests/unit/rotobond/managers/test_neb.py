"""Tests for rotobond.managers.neb_manager."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from ase import Atoms

from rotobond.managers.neb_manager import NEBManager


@pytest.fixture
def neb_manager(mock_logger: MagicMock, tmp_path: Path) -> NEBManager:
    """Return an ``NEBManager`` with six images working in a temp directory."""
    return NEBManager(
        logger=mock_logger,
        n_images=6,
        work_dir=str(tmp_path),
        fmax_ci=0.15,
        fmax_prerelax=0.50,
    )


def _make_image(energy: float = -100.0) -> Atoms:
    """Build a water image with a mocked calculator.

    Args:
        energy: Potential energy returned by the mocked calculator.

    Returns:
        Water ``Atoms`` with zero forces and the given energy.
    """
    atoms = Atoms("H2O", positions=[(0, 0, 0), (0, 1, 0), (0, 0, 1)])
    calc = MagicMock()
    calc.get_potential_energy.return_value = energy
    calc.get_forces.return_value = np.zeros((3, 3))
    atoms.calc = calc
    return atoms


class TestNEBManagerInit:
    """Tests for ``NEBManager`` construction."""

    def test_defaults(self, mock_logger: MagicMock, tmp_path: Path) -> None:
        """Use the default thresholds and save interval."""
        mgr = NEBManager(mock_logger, 6, str(tmp_path))
        assert mgr.n_images == 6
        assert mgr.fmax_ci == 0.15
        assert mgr.fmax_prerelax == 0.50
        assert mgr.save_interval == 10

    def test_custom_values(self, mock_logger: MagicMock, tmp_path: Path) -> None:
        """Store custom thresholds, step limits and flags."""
        mgr = NEBManager(
            mock_logger, 8, str(tmp_path),
            fmax_ci=0.1, fmax_prerelax=0.3,
            max_steps_prerelax=50, max_steps_ci=200,
            save_interval=5, parallel=True,
        )
        assert mgr.n_images == 8
        assert mgr.fmax_ci == 0.1
        assert mgr.fmax_prerelax == 0.3
        assert mgr.max_steps_prerelax == 50
        assert mgr.max_steps_ci == 200
        assert mgr.save_interval == 5
        assert mgr.parallel is True


class TestUpsamplePath:
    """Tests for ``NEBManager.upsample_path``."""

    def test_upsample_two_to_three(self, neb_manager: NEBManager) -> None:
        """Insert one image between two endpoints."""
        imgs = [_make_image(e) for e in [-100, -90]]
        result = neb_manager.upsample_path(imgs, extra_points_per_segment=1)
        assert len(result) == 3

    def test_upsample_preserves_endpoints(self, neb_manager: NEBManager) -> None:
        """Grow a three-image path when upsampling."""
        imgs = [_make_image(e) for e in [-100, -95, -90]]
        result = neb_manager.upsample_path(imgs, extra_points_per_segment=1)
        assert len(result) > 3

    def test_upsample_with_multiple_segments(self, neb_manager: NEBManager) -> None:
        """Insert the requested number of points in every segment."""
        imgs = [_make_image(e) for e in [-100, -95, -80, -90]]
        result = neb_manager.upsample_path(imgs, extra_points_per_segment=1)
        assert len(result) == len(imgs) + (len(imgs) - 1) * 1


class TestSaveTransitionState:
    """Tests for ``NEBManager.save_transition_state``."""

    def test_saves_and_returns(self, neb_manager: NEBManager, tmp_path: Path) -> None:
        """Write the TS file and return atoms tagged with its energy."""
        img = _make_image(-100.5)
        out = tmp_path / "ts.xyz"
        result = neb_manager.save_transition_state(img, 3, -100.5, str(out))
        assert out.exists()
        assert isinstance(result, Atoms)
        assert result.info.get("E") == "-100.5000000000"


class TestRunNEBFailure:
    """Tests for ``NEBManager.run_neb`` error handling."""

    @patch("rotobond.managers.neb_manager.write")
    @patch("rotobond.managers.neb_manager.LBFGS")
    @patch("rotobond.managers.neb_manager.DyNEB")
    def test_prerelax_failure_raises(self, mock_dyneb: MagicMock, mock_lbfgs: MagicMock, _mock_write: MagicMock, neb_manager: NEBManager) -> None:
        """Raise ``RuntimeError`` when the pre-relaxation fails."""
        mock_lbfgs.return_value.run.side_effect = ValueError("SCF blew up")
        mock_lbfgs.return_value.nsteps = 3
        images = [_make_image(e) for e in [-100.0, -80.0, -60.0, -100.0]]

        with pytest.raises(RuntimeError, match="pre-relaxation failed"):
            neb_manager.run_neb(images)


class TestCreateOptimizedNEBImages:
    """Tests for ``NEBManager.create_optimized_neb_images``."""

    def test_product_uses_user_fmax(self, neb_manager: NEBManager, ethanol_atoms: Atoms) -> None:
        """Pre-relax intermediates loosely and the product with the user fmax."""
        mock_opt = MagicMock()
        mock_opt.fmax = 0.02
        mock_opt.run_optimization.side_effect = lambda atoms, **kw: atoms
        ethanol_atoms.calc = MagicMock()

        neb_manager.create_optimized_neb_images(
            mock_opt, [[0], [1]], ethanol_atoms, [0, 0, 1, 2], 180.0, [2, 6, 7, 8], extend=False
        )

        fmaxes = [c.kwargs["fmax"] for c in mock_opt.run_optimization.call_args_list]
        assert fmaxes[:-1] == [0.15] * (len(fmaxes) - 1)
        assert fmaxes[-1] is None  # product falls back to opt_manager.fmax
        assert mock_opt.fmax == 0.02

    @patch("rotobond.managers.neb_manager.OptimizationManager")
    def test_creates_correct_number(self, mock_opt_mgr_cls: MagicMock, neb_manager: NEBManager, ethanol_atoms: Atoms) -> None:
        """Return the images plus reactant and product."""
        mock_opt = MagicMock()
        mock_opt.run_optimization.side_effect = lambda atoms, **kw: atoms
        ethanol_atoms.calc = MagicMock()
        constraints = [[0], [1]]
        dihedral = [0, 0, 1, 2]
        mask = [2, 6, 7, 8]

        result = neb_manager.create_optimized_neb_images(
            mock_opt, constraints, ethanol_atoms, dihedral, 180.0, mask, extend=False
        )
        assert len(result) == 8  # n_images + 2 (reactant + product)

    @patch("rotobond.managers.neb_manager.OptimizationManager")
    def test_creates_more_with_extend(self, mock_opt_mgr_cls: MagicMock, neb_manager: NEBManager, ethanol_atoms: Atoms) -> None:
        """Upsample the path when ``extend`` is True."""
        mock_opt = MagicMock()
        mock_opt.run_optimization.side_effect = lambda atoms, **kw: atoms
        ethanol_atoms.calc = MagicMock()
        constraints = [[0], [1]]
        dihedral = [0, 0, 1, 2]
        mask = [2, 6, 7, 8]

        neb_manager.upsample_path = MagicMock()  # type: ignore[method-assign]
        neb_manager.upsample_path.return_value = [ethanol_atoms.copy() for _ in range(14)]

        result = neb_manager.create_optimized_neb_images(
            mock_opt, constraints, ethanol_atoms, dihedral, 180.0, mask, extend=True
        )
        assert len(result) > 8
        neb_manager.upsample_path.assert_called_once()
