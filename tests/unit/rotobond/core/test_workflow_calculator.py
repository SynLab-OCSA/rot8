"""Calculator of the path search: ML engines and ORCA through enan_calculators."""

from pathlib import Path
from unittest.mock import MagicMock, patch

from ase import Atoms

from rotobond.core.workflow import Rot8Workflow
from rotobond.managers.config import WorkflowSettings


def _wf(tmp_path: Path, **kw: str | int | None) -> Rot8Workflow:
    """Workflow on a dummy molecule with the given settings."""
    s = WorkflowSettings(dihedral_indices=[0, 1, 2, 3], angle=180.0, **kw)
    return Rot8Workflow(Atoms("H4"), s, MagicMock(), work_dir=tmp_path)


@patch("rotobond.core.workflow.get_ase_calculator")
def test_orca_calculator(mock_get: MagicMock, tmp_path: Path) -> None:
    """ORCA gets functional, basis, add_input, cpu, its own directory and EnGrad."""
    calc = MagicMock()
    calc.parameters = {"orcasimpleinput": "B3LYP def2-SVP nopop"}
    mock_get.return_value = calc
    wf = _wf(tmp_path, engine="orca", method="B3LYP", basis="def2-SVP",
             add_input="D3BJ RIJCOSX def2/J", cpu=16, charge=1)
    assert wf._calculator() is calc
    args, kwargs = mock_get.call_args
    assert args == ("orca",)
    assert kwargs["method"] == "B3LYP" and kwargs["basis"] == "def2-SVP"
    assert kwargs["add_input"] == "D3BJ RIJCOSX def2/J" and kwargs["cpu"] == 16
    assert kwargs["charge"] == 1
    assert kwargs["directory"] == str(tmp_path / "orca")
    assert calc.parameters["orcasimpleinput"].endswith(" EnGrad")


@patch("rotobond.core.workflow.get_ase_calculator")
def test_ml_calculator_unchanged(mock_get: MagicMock, tmp_path: Path) -> None:
    """ML engines get no basis, cpu or directory."""
    _wf(tmp_path, engine="uma", method="uma-s-1p2.pt", task="omol")._calculator()
    args, kwargs = mock_get.call_args
    assert args == ("uma",)
    assert kwargs["task"] == "omol"
    assert not {"basis", "cpu", "directory", "add_input"} & kwargs.keys()


def test_run_rejects_broken_product(tmp_path: Path) -> None:
    """A path that cleaves a bond of the reactant is a failure, not a TS."""
    import pytest
    from ase.build import molecule
    wf = _wf(tmp_path)
    reactant = molecule("CH4")
    prod = reactant.copy()
    prod.positions[1] = reactant.positions[0] + 3.0 * (reactant.positions[1] - reactant.positions[0])
    with patch.object(Rot8Workflow, "_search", return_value=(reactant.copy(), -1.0, prod, reactant)):
        with pytest.raises(RuntimeError, match="broke bonds 0-1 in the product"):
            wf.run()


def test_run_keeps_intact_path(tmp_path: Path) -> None:
    """An intact path is returned unchanged."""
    from ase.build import molecule
    wf = _wf(tmp_path)
    r = molecule("CH4")
    with patch.object(Rot8Workflow, "_search", return_value=(r, -2.0, r, r)):
        assert wf.run() == (r, -2.0, r)
