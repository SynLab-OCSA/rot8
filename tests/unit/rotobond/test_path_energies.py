"""Tests for the path energy sidecar files."""

from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator

from rotobond.utils.path_energies import energies_file, save_image_energies, save_path_energies


def test_save_path_energies(tmp_path: Path) -> None:
    """Energies are written next to the XYZ with full precision."""
    out = save_path_energies(tmp_path / "initial_path.xyz", [-1.123456789, -1.0])
    assert out == energies_file(tmp_path / "initial_path.xyz") == tmp_path / "initial_path.energies"
    assert np.loadtxt(out) == pytest.approx([-1.123456789, -1.0])


def test_save_image_energies_uses_cached_results(tmp_path: Path) -> None:
    """Cached energies are saved; a missing one skips the file."""
    images = []
    for e in (-2.0, -1.5):
        a = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
        a.calc = SinglePointCalculator(a, energy=e)
        images.append(a)
    out = save_image_energies(tmp_path / "p.xyz", images)
    assert out is not None and np.loadtxt(out) == pytest.approx([-2.0, -1.5])
    images.append(Atoms("H"))
    assert save_image_energies(tmp_path / "q.xyz", images) is None
    assert not (tmp_path / "q.energies").exists()
