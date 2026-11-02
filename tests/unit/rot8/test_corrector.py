from unittest.mock import MagicMock, patch

import pytest
from ase import Atoms

from rot8.core.corrector import correct_conformer


@pytest.fixture
def passthrough_optimizer():
    with patch("rot8.core.corrector.OptimizationManager") as cls:
        cls.return_value.run_optimization.side_effect = lambda atoms, **kw: atoms
        yield cls.return_value


class TestCorrectConformer:
    @pytest.mark.usefixtures("passthrough_optimizer")
    def test_returns_atoms_without_calculator(self, ethanol_atoms):
        result = correct_conformer(
            ethanol_atoms,
            [0, 0, 1, 2],
            10.0,
            calculator=None,
            n_steps=2,
        )
        assert isinstance(result, Atoms)
        assert result.calc is None

    @pytest.mark.usefixtures("passthrough_optimizer")
    def test_preserves_n_atoms(self, ethanol_atoms):
        result = correct_conformer(
            ethanol_atoms,
            [0, 0, 1, 2],
            15.0,
            calculator=None,
            n_steps=2,
        )
        assert len(result) == len(ethanol_atoms)

    @patch("rot8.core.corrector.OptimizationManager")
    @patch("rot8.core.corrector.get_topology_constraints")
    @patch("rot8.core.corrector.get_moving_fragment")
    def test_with_mock_optimizer(self, mock_moving, mock_topology, mock_opt_mgr_cls, ethanol_atoms):
        mock_moving.return_value = [1, 2, 6, 7, 8]
        mock_topology.return_value = [[1], [2], [6], [7], [8]]

        mock_opt = MagicMock()
        mock_opt.run_optimization.side_effect = lambda atoms, **kw: atoms
        mock_opt_mgr_cls.return_value = mock_opt

        result = correct_conformer(
            ethanol_atoms,
            [0, 0, 1, 2],
            20.0,
            calculator=MagicMock(),
            n_steps=2,
        )
        assert isinstance(result, Atoms)
        assert mock_opt.run_optimization.call_count == 2

    @patch("rot8.core.corrector.get_moving_fragment", return_value=[])
    def test_empty_moving_mask_returns_original(self, _mock_moving, passthrough_optimizer):
        atoms = Atoms("H2O", positions=[[0, 0, 0], [0, 1, 0], [0, 0, 1]])
        result = correct_conformer(atoms, [0, 1, 2, 3], 10.0, calculator=None, n_steps=2)
        assert result is atoms
        passthrough_optimizer.run_optimization.assert_not_called()

    def test_optimizer_failure_propagates(self, ethanol_atoms):
        with pytest.raises(RuntimeError):
            correct_conformer(ethanol_atoms, [0, 0, 1, 2], 10.0, calculator=None, n_steps=2)

    def test_per_step_fmax(self, ethanol_atoms, passthrough_optimizer):
        correct_conformer(ethanol_atoms, [0, 0, 1, 2], 10.0, calculator=None, n_steps=3)
        fmaxes = [c.kwargs["fmax"] for c in passthrough_optimizer.run_optimization.call_args_list]
        assert fmaxes == [0.15, 0.15, 0.05]
