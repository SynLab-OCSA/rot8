"""Tests for rotobond.core.transform."""

from unittest.mock import MagicMock

import numpy as np
from ase import Atoms

from rotobond.core.transform import apply_rodrigues_rotation


class TestApplyRodriguesRotation:
    """Tests for ``apply_rodrigues_rotation``."""

    def test_zero_rotation_returns_same_positions(self, ethanol_atoms: Atoms, mock_logger: MagicMock) -> None:
        """Leave positions unchanged for a zero-degree rotation."""
        mask = [1, 2, 6, 7, 8]
        result = apply_rodrigues_rotation(ethanol_atoms, [0, 0, 1], mask, 0.0, mock_logger)
        np.testing.assert_array_almost_equal(result, ethanol_atoms.get_positions())

    def test_180_rotation_reverses_fragment(self, h2o2_atoms: Atoms, mock_logger: MagicMock) -> None:
        """Keep atoms outside the mask fixed under a 180-degree rotation."""
        mask = [2, 3]
        result = apply_rodrigues_rotation(h2o2_atoms, [0, 1, 2], mask, 180.0, mock_logger)
        original = h2o2_atoms.get_positions()

        np.testing.assert_array_almost_equal(result[0], original[0])
        np.testing.assert_array_almost_equal(result[1], original[1])

    def test_empty_mask_returns_original(self, ethanol_atoms: Atoms, mock_logger: MagicMock) -> None:
        """Return the original positions and log a warning for an empty mask."""
        result = apply_rodrigues_rotation(ethanol_atoms, [0, 1, 2], [], 90.0, mock_logger)
        np.testing.assert_array_almost_equal(result, ethanol_atoms.get_positions())
        mock_logger.geom_empty_mask.assert_called_once()

    def test_preserves_bond_length(self, h2o2_atoms: Atoms, mock_logger: MagicMock) -> None:
        """Preserve the length of the rotation-axis bond."""
        original = h2o2_atoms.get_positions()
        mask = [2, 3]
        result = apply_rodrigues_rotation(h2o2_atoms, [0, 1, 2], mask, 90.0, mock_logger)

        def dist(a: np.ndarray, b: np.ndarray) -> float:
            """Return the Euclidean distance between two points."""
            return float(np.linalg.norm(a - b))

        original_bond = dist(original[1], original[2])
        rotated_bond = dist(result[1], result[2])
        assert abs(original_bond - rotated_bond) < 1e-10

    def test_returns_copy_not_inplace(self, ethanol_atoms: Atoms, mock_logger: MagicMock) -> None:
        """Return new positions without modifying the input atoms."""
        original = ethanol_atoms.get_positions().copy()
        mask = [1, 2, 6, 7, 8]
        apply_rodrigues_rotation(ethanol_atoms, [0, 0, 1], mask, 45.0, mock_logger)
        np.testing.assert_array_almost_equal(ethanol_atoms.get_positions(), original)
