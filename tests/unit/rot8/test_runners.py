"""Tests for the EnAn and rot8 runners and the work_in_dir context manager."""

import json
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from ase import Atoms

from rot8.runners import EnAnRunner, Rot8Runner, work_in_dir


class TestWorkInDir:
    """Tests for the work_in_dir context manager."""

    def test_changes_and_restores_dir(self, tmp_path: Path) -> None:
        """Create and enter the directory, then restore the original one."""
        original = os.getcwd()
        target = tmp_path / "subdir"
        with work_in_dir(str(target)):
            assert os.getcwd() == str(target)
            assert target.exists()
        assert os.getcwd() == original

    def test_restores_on_exception(self, tmp_path: Path) -> None:
        """Restore the original directory when the body raises."""
        original = os.getcwd()
        target = tmp_path / "subdir"
        with pytest.raises(RuntimeError):
            with work_in_dir(str(target)):
                raise RuntimeError("boom")
        assert os.getcwd() == original


class TestEnAnRunner:
    """Tests for EnAnRunner."""

    @pytest.fixture
    def base_args(self) -> MagicMock:
        """Return CLI arguments for the EnAn runner.

        Returns:
            A mock namespace with the options EnAnRunner reads.
        """
        ns = MagicMock()
        ns.cpu = 8
        ns.disable_color = False
        ns.exclude_H = True
        ns.dihedral = [0, 1, 2, 3]
        return ns

    @pytest.fixture
    def runner(self, base_args: MagicMock) -> EnAnRunner:
        """Return an EnAn runner built from ``base_args``."""
        return EnAnRunner(base_args)

    def test_inject_ts(self, runner: EnAnRunner, tmp_path: Path, sample_protocol: Path) -> None:
        """Mark every optimisation step of the protocol as a TS search."""
        result = runner._inject_ts(str(sample_protocol), str(tmp_path))
        with open(result) as f:
            data = json.load(f)
        for step in data.values():
            if isinstance(step, dict) and step.get("opt"):
                assert step.get("ts") is True

    def test_build_enan_args_min(self, runner: EnAnRunner) -> None:
        """Pass the ensemble with -e in minimum mode."""
        args = runner._build_enan_args("ensemble.xyz", "protocol.json", "min")
        assert "-e" in args
        assert "ensemble.xyz" in args

    def test_build_enan_args_exclude_H(self, base_args: MagicMock) -> None:
        """Add --exclude-H when hydrogens are not excluded."""
        base_args.exclude_H = False
        runner = EnAnRunner(base_args)
        args = runner._build_enan_args("ensemble.xyz", "protocol.json", "min")
        assert "--exclude-H" in args

    def test_build_enan_args_ts(self, runner: EnAnRunner) -> None:
        """Use the TS log file in TS mode."""
        args = runner._build_enan_args("ensemble.xyz", "protocol.json", "ts")
        assert "enan_ts.log" in args

    def test_build_enan_args_frozen(self, runner: EnAnRunner) -> None:
        """Use the frozen log file in frozen mode."""
        args = runner._build_enan_args("ensemble.xyz", "protocol.json", "frozen")
        assert "enan_frozen.log" in args

    def test_build_enan_args_disable_color(self, base_args: MagicMock) -> None:
        """Forward --disable-color when colours are disabled."""
        base_args.disable_color = True
        runner = EnAnRunner(base_args)
        args = runner._build_enan_args("e.xyz", "p.json", "min")
        assert "--disable-color" in args

    @patch("rot8.runners.enan.enan_launch")
    def test_optimize_min(self, mock_enan: MagicMock, runner: EnAnRunner, tmp_path: Path, sample_protocol: Path) -> None:
        """Return the final ensemble path of a minimum optimisation."""
        ensemble = tmp_path / "input.xyz"
        ensemble.write_text("3\nH2O\nH 0 0 0\nH 0 1 0\nO 0 0 1\n")

        out_dir = tmp_path / "opt_out"
        result = runner.optimize(str(ensemble), str(sample_protocol), str(out_dir), mode="min")

        expected = str(out_dir / "final_ensemble.xyz")
        assert result == expected
        assert os.path.exists(out_dir)

    @patch("rot8.runners.enan.enan_launch")
    def test_optimize_ts(self, mock_enan: MagicMock, runner: EnAnRunner, tmp_path: Path, sample_protocol: Path) -> None:
        """Write a TS protocol for a TS optimisation."""
        ensemble = tmp_path / "input.xyz"
        ensemble.write_text("3\nH2O\nH 0 0 0\nH 0 1 0\nO 0 0 1\n")

        out_dir = tmp_path / "ts_out"
        runner.optimize(str(ensemble), str(sample_protocol), str(out_dir), mode="ts")

        assert os.path.exists(os.path.join(str(out_dir), "protocol_ts.json"))

    @patch("rot8.runners.enan.enan_launch")
    def test_optimize_frozen(self, mock_enan: MagicMock, runner: EnAnRunner, tmp_path: Path, sample_protocol: Path) -> None:
        """Write a frozen protocol for a frozen optimisation."""
        ensemble = tmp_path / "input.xyz"
        ensemble.write_text("3\nH2O\nH 0 0 0\nH 0 1 0\nO 0 0 1\n")

        out_dir = tmp_path / "frozen_out"
        runner.optimize(
            str(ensemble), str(sample_protocol), str(out_dir), mode="frozen"
        )

        assert os.path.exists(os.path.join(str(out_dir), "protocol_frozen.json"))

    @patch("rot8.runners.enan.enan_launch.main")
    def test_sys_argv_restored(self, mock_main: MagicMock, runner: EnAnRunner, tmp_path: Path, sample_protocol: Path) -> None:
        """Restore sys.argv after running EnAn."""
        ensemble = tmp_path / "input.xyz"
        ensemble.write_text("3\nH2O\nH 0 0 0\nH 0 1 0\nO 0 0 1\n")

        original_argv = ["original_prog", "arg1"]
        with patch.object(sys, "argv", original_argv):
            runner.optimize(str(ensemble), str(sample_protocol), str(tmp_path / "out"), mode="min")
            assert sys.argv == original_argv

    @patch("rot8.runners.enan.run_pca_cli")
    def test_run_pca(self, mock_pca_cli: MagicMock, runner: EnAnRunner, tmp_path: Path) -> None:
        """Combine the ensembles and return the clustered output path."""
        e1 = tmp_path / "ens1.xyz"
        e1.write_text("3\nWAT\nO 0 0 0\nH 0 1 0\nH 0 0 1\n")
        e2 = tmp_path / "ens2.xyz"
        e2.write_text("3\nWAT\nO 0 0 1\nH 0 1 1\nH 0 0 2\n")

        out_dir = tmp_path / "pca_out"
        result = runner.run_pca([str(e1), str(e2)], str(out_dir))
        assert os.path.exists(os.path.join(str(out_dir), "combined_ensembles.xyz"))
        assert result == str(out_dir / "clustered.xyz")


class TestBuildFrozenProtocol:
    """Tests for EnAnRunner._build_frozen_protocol."""

    def test_dihedral_fix_type(self, tmp_path: Path) -> None:
        """Constrain the whole dihedral with the dihedral fix type."""
        protocol_file = tmp_path / "simple.json"
        protocol_file.write_text(json.dumps({
            "0": {"opt": True}
        }))
        result = EnAnRunner._build_frozen_protocol(
            str(protocol_file), str(tmp_path), [5, 6, 7, 8], fix_type="dihedral"
        )
        with open(result) as f:
            data = json.load(f)
        assert data["0"]["constraints"] == [[5, 6, 7, 8]]

    def test_atom_fix_type(self, tmp_path: Path) -> None:
        """Constrain each dihedral atom with the atom fix type."""
        protocol_file = tmp_path / "simple.json"
        protocol_file.write_text(json.dumps({
            "0": {"opt": True}
        }))
        result = EnAnRunner._build_frozen_protocol(
            str(protocol_file), str(tmp_path), [5, 6, 7, 8], fix_type="atom"
        )
        with open(result) as f:
            data = json.load(f)
        assert data["0"]["constraints"] == [[5], [6], [7], [8]]

    def test_atom_fix_ts_step_no_constraints(self, tmp_path: Path) -> None:
        """Leave the TS step unconstrained with the atom fix type."""
        protocol_file = tmp_path / "simple.json"
        protocol_file.write_text(json.dumps({
            "0": {"opt": True}
        }))
        result = EnAnRunner._build_frozen_protocol(
            str(protocol_file), str(tmp_path), [1, 2, 3, 4], fix_type="atom"
        )
        with open(result) as f:
            data = json.load(f)
        assert "constraints" not in data["1"]

    def test_appends_to_existing_constraints_dihedral(self, tmp_path: Path) -> None:
        """Append the dihedral to existing constraints."""
        protocol_file = tmp_path / "existing.json"
        protocol_file.write_text(json.dumps({
            "0": {"opt": True, "constraints": [[0, 1, 2, 3]]}
        }))
        result = EnAnRunner._build_frozen_protocol(
            str(protocol_file), str(tmp_path), [4, 5, 6, 7], fix_type="dihedral"
        )
        with open(result) as f:
            data = json.load(f)
        assert data["0"]["constraints"] == [[0, 1, 2, 3], [4, 5, 6, 7]]

    def test_appends_to_existing_constraints_atom(self, tmp_path: Path) -> None:
        """Append the dihedral atoms to existing constraints."""
        protocol_file = tmp_path / "existing.json"
        protocol_file.write_text(json.dumps({
            "0": {"opt": True, "constraints": [[0, 1, 2, 3]]}
        }))
        result = EnAnRunner._build_frozen_protocol(
            str(protocol_file), str(tmp_path), [4, 5, 6, 7], fix_type="atom"
        )
        with open(result) as f:
            data = json.load(f)
        assert data["0"]["constraints"] == [[0, 1, 2, 3], [4], [5], [6], [7]]

    def test_ts_step_keeps_original_constraints(self, tmp_path: Path) -> None:
        """Keep the original constraints in the TS step."""
        protocol_file = tmp_path / "existing.json"
        protocol_file.write_text(json.dumps({
            "0": {"opt": True, "constraints": [[8, 9, 10, 11]]}
        }))
        result = EnAnRunner._build_frozen_protocol(
            str(protocol_file), str(tmp_path), [0, 1, 2, 3], fix_type="dihedral"
        )
        with open(result) as f:
            data = json.load(f)
        assert data["1"]["constraints"] == [[8, 9, 10, 11]]

    def test_single_opt_step(self, tmp_path: Path) -> None:
        """Split one optimisation step into a constrained step and a TS step."""
        protocol_file = tmp_path / "simple.json"
        protocol_file.write_text(json.dumps({
            "0": {
                "calculator": "aimnet",
                "functional": "aimnet2",
                "opt": True,
                "freq": True,
                "loc_freq": [[7, 6, 1, 0]],
            }
        }))
        dihedral = [5, 6, 7, 8]

        result = EnAnRunner._build_frozen_protocol(
            str(protocol_file), str(tmp_path), dihedral
        )
        with open(result) as f:
            data = json.load(f)

        assert list(data.keys()) == ["0", "1"]

        constrained = data["0"]
        assert constrained["opt"] is True
        assert constrained["calculator"] == "aimnet"
        assert constrained["functional"] == "aimnet2"
        assert constrained["freq"] is True
        assert constrained["loc_freq"] == [[7, 6, 1, 0]]
        assert "ts" not in constrained
        assert constrained["constraints"] == [dihedral]
        assert constrained["fmax"] == pytest.approx(0.0625)

        ts_step = data["1"]
        assert ts_step["opt"] is True
        assert ts_step["calculator"] == "aimnet"
        assert ts_step["functional"] == "aimnet2"
        assert ts_step["freq"] is True
        assert ts_step["loc_freq"] == [[7, 6, 1, 0]]
        assert ts_step["ts"] is True
        assert "constraints" not in ts_step
        assert "fmax" not in ts_step

    def test_no_prune_on_both_steps(self, tmp_path: Path) -> None:
        """Disable energy-window pruning on the constrained step and on the TS step."""
        protocol_file = tmp_path / "simple.json"
        protocol_file.write_text(json.dumps({
            "0": {"opt": True, "freq": True}
        }))
        result = EnAnRunner._build_frozen_protocol(
            str(protocol_file), str(tmp_path), [0, 1, 2, 3]
        )
        with open(result) as f:
            data = json.load(f)
        assert data["0"]["no_prune"] is True
        assert data["1"]["no_prune"] is True

    def test_fmax_from_protocol(self, tmp_path: Path) -> None:
        """Derive constrained-step fmax from the protocol thresholds."""
        protocol_file = tmp_path / "with_fmax.json"
        protocol_file.write_text(json.dumps({
            "0": {"opt": True, "fmax": 0.05},
            "1": {"opt": True, "fmax": 0.01},
            "2": {"opt": True},
        }))
        result = EnAnRunner._build_frozen_protocol(
            str(protocol_file), str(tmp_path), [0, 1, 2, 3]
        )
        with open(result) as f:
            data = json.load(f)

        assert data["0"]["fmax"] == pytest.approx(0.0625)
        assert data["1"]["fmax"] == 0.05
        assert data["2"]["fmax"] == pytest.approx(0.0125)
        assert data["3"]["fmax"] == 0.01
        assert data["4"]["fmax"] == pytest.approx(0.0625)
        assert "fmax" not in data["5"]

    def test_with_non_opt_steps(self, tmp_path: Path, sample_protocol: Path) -> None:
        """Give each optimisation step either a TS flag or constraints."""
        dihedral = [0, 1, 2, 3]
        result = EnAnRunner._build_frozen_protocol(
            str(sample_protocol), str(tmp_path), dihedral
        )
        with open(result) as f:
            data = json.load(f)

        assert len(data) == 5

        for step in data.values():
            if isinstance(step, dict) and step.get("opt"):
                has_ts = step.get("ts") is True
                has_constraint = "constraints" in step
                assert has_ts != has_constraint, (
                    f"Step must have either ts or constraints, not both or neither: {step}"
                )
                if has_constraint:
                    assert step["constraints"] == [dihedral]

    def test_opt_then_non_opt(self, tmp_path: Path) -> None:
        """Keep a trailing non-optimisation step after the TS step."""
        protocol_file = tmp_path / "mixed.json"
        protocol_file.write_text(json.dumps({
            "0": {
                "calculator": "aimnet",
                "functional": "aimnet2",
                "opt": True,
                "freq": True,
                "loc_freq": [[7, 6, 1, 0]],
            },
            "1": {
                "calculator": "aimnet",
                "functional": "ABC",
            },
        }))
        dihedral = [1, 2, 3, 4]

        result = EnAnRunner._build_frozen_protocol(
            str(protocol_file), str(tmp_path), dihedral
        )
        with open(result) as f:
            data = json.load(f)

        assert list(data.keys()) == ["0", "1", "2"]

        constrained = data["0"]
        assert constrained["constraints"] == [dihedral]
        assert "ts" not in constrained

        ts_step = data["1"]
        assert ts_step["ts"] is True
        assert "constraints" not in ts_step

        non_opt = data["2"]
        assert non_opt == {"calculator": "aimnet", "functional": "ABC"}

    def test_non_opt_then_opt_then_non_opt(self, tmp_path: Path) -> None:
        """Keep non-optimisation steps around the split optimisation."""
        protocol_file = tmp_path / "non_opt_opt_non_opt.json"
        protocol_file.write_text(json.dumps({
            "0": {
                "calculator": "aimnet",
                "functional": "ABC_easy",
            },
            "1": {
                "calculator": "aimnet",
                "functional": "aimnet2",
                "opt": True,
                "freq": True,
                "loc_freq": [[7, 6, 1, 0]],
            },
            "2": {
                "calculator": "aimnet",
                "functional": "ABC",
            },
        }))
        dihedral = [1, 2, 3, 4]

        result = EnAnRunner._build_frozen_protocol(
            str(protocol_file), str(tmp_path), dihedral
        )
        with open(result) as f:
            data = json.load(f)

        assert list(data.keys()) == ["0", "1", "2", "3"]

        non_opt_0 = data["0"]
        assert non_opt_0 == {"calculator": "aimnet", "functional": "ABC_easy"}

        constrained = data["1"]
        assert constrained["opt"] is True
        assert constrained["constraints"] == [dihedral]
        assert "ts" not in constrained

        ts_step = data["2"]
        assert ts_step["opt"] is True
        assert ts_step["ts"] is True
        assert "constraints" not in ts_step

        non_opt_2 = data["3"]
        assert non_opt_2 == {"calculator": "aimnet", "functional": "ABC"}


class TestRot8Runner:
    """Tests for Rot8Runner."""

    @pytest.fixture
    def base_args(self) -> MagicMock:
        """Return CLI arguments for the rot8 runner.

        Returns:
            A mock namespace with the options Rot8Runner reads.
        """
        ns = MagicMock()
        ns.engine = "tblite"
        ns.method = "GFN2-xTB"
        ns.fmax_ci = 0.15
        ns.fmax_prerelax = 0.50
        ns.cpu = 8
        ns.dihedral_indices = [0, 1, 2, 3]
        ns.n_images = 6
        ns.angle = 180.0
        ns.charge = 0
        ns.mult = 1
        ns.solvent = None
        ns.extend = False
        return ns

    @pytest.fixture
    def runner(self, base_args: MagicMock) -> Rot8Runner:
        """Return a rot8 runner built from ``base_args``."""
        return Rot8Runner(base_args)

    @patch("rot8.runners.rot8.run_rotobond")
    def test_rotate_outputs(self, mock_run: MagicMock, runner: Rot8Runner, tmp_path: Path) -> None:
        """Return the CI and product ensemble paths."""
        ensemble = tmp_path / "input.xyz"
        ensemble.write_text("3\nH2O\nO 0 0 0\nH 0 1 0\nH 0 0 1\n")

        ts_path, prod_path = runner.rotate(
            str(ensemble), [0, 1, 2, 3], 180.0, str(tmp_path / "rot_out")
        )
        assert "all_CI_structures.xyz" in ts_path
        assert "all_Prod_structures.xyz" in prod_path

    @patch("rot8.runners.rot8.run_rotobond")
    def test_sys_argv_restored(self, mock_run: MagicMock, runner: Rot8Runner, tmp_path: Path) -> None:
        """Restore sys.argv after running rotobond."""
        ensemble = tmp_path / "input.xyz"
        ensemble.write_text("3\nH2O\nO 0 0 0\nH 0 1 0\nH 0 0 1\n")

        original_argv = ["original_prog", "arg1"]
        with patch.object(sys, "argv", original_argv):
            runner.rotate(
                str(ensemble), [0, 1, 2, 3], 180.0, str(tmp_path / "rot_out")
            )

    @patch("rot8.runners.rot8.build_calculator")
    @patch("rot8.core.corrector.correct_conformer")
    @patch("rot8.core.dihedral.correct_ensemble_by_dihedral")
    def test_correct_discards_failed_conformer(
        self, mock_plan: MagicMock, mock_correct: MagicMock, _mock_calc: MagicMock, runner: Rot8Runner, mock_logger: MagicMock, h2o_atoms: Atoms, tmp_path: Path
    ) -> None:
        """Drop a conformer whose correction fails and log the error."""
        from ase.io import read

        from rot8.core.dihedral import CorrectionPlan

        mock_plan.return_value = CorrectionPlan(n_corrected=2, corrections={0: 10.0, 1: 20.0})

        def _correct(
            atoms: Atoms, dihedral: list[int], angle: float, calculator: object | None = None
        ) -> Atoms:
            """Fail for the conformer whose correction angle is 20 degrees."""
            if angle == 20.0:
                raise RuntimeError("calculator crashed")
            return atoms

        mock_correct.side_effect = _correct
        atoms_list = [h2o_atoms.copy() for _ in range(3)]

        out_path, _ = runner.correct(atoms_list, [0, 1, 2, 3], mock_logger, work_dir=str(tmp_path))

        assert len(read(out_path, index=":")) == 2
        mock_logger.error.assert_called_once()

    @patch("rot8.runners.rot8.build_calculator")
    @patch("rot8.core.corrector.correct_conformer", side_effect=RuntimeError("boom"))
    @patch("rot8.core.dihedral.correct_ensemble_by_dihedral")
    def test_correct_all_failed_raises(
        self, mock_plan: MagicMock, _mock_correct: MagicMock, _mock_calc: MagicMock, runner: Rot8Runner, mock_logger: MagicMock, h2o_atoms: Atoms, tmp_path: Path
    ) -> None:
        """Raise when every conformer correction fails."""
        from rot8.core.dihedral import CorrectionPlan

        mock_plan.return_value = CorrectionPlan(n_corrected=1, corrections={0: 10.0})

        with pytest.raises(RuntimeError, match="every conformer"):
            runner.correct([h2o_atoms.copy()], [0, 1, 2, 3], mock_logger, work_dir=str(tmp_path))

    @patch("rotobond.core.workflow.get_ase_calculator")
    @patch("rot8.core.corrector.correct_conformer")
    @patch("rot8.core.dihedral.correct_ensemble_by_dihedral")
    def test_correct_orca_calculator(
        self, mock_plan: MagicMock, mock_correct: MagicMock, mock_get: MagicMock, base_args: MagicMock, mock_logger: MagicMock, h2o_atoms: Atoms, tmp_path: Path
    ) -> None:
        """ORCA corrections get basis, cpu, add_input, EnGrad and their own directory."""
        from rot8.core.dihedral import CorrectionPlan

        base_args.engine = "orca"
        base_args.method = "B3LYP"
        base_args.basis = "def2-SVP"
        base_args.add_input = "D3BJ"
        base_args.task = None
        calc = MagicMock()
        calc.parameters = {"orcasimpleinput": "B3LYP def2-SVP nopop"}
        mock_get.return_value = calc
        mock_plan.return_value = CorrectionPlan(n_corrected=1, corrections={0: 10.0})
        mock_correct.return_value = h2o_atoms.copy()

        Rot8Runner(base_args).correct([h2o_atoms.copy()], [0, 1, 2, 3], mock_logger, work_dir=str(tmp_path))

        args, kwargs = mock_get.call_args
        assert args == ("orca",)
        assert kwargs["basis"] == "def2-SVP" and kwargs["cpu"] == 8 and kwargs["add_input"] == "D3BJ"
        assert kwargs["directory"] == str(tmp_path / "dihedral_correction" / "orca")
        assert calc.parameters["orcasimpleinput"].endswith(" EnGrad")
        assert mock_correct.call_args.kwargs["calculator"] is calc


class TestTsMode:
    """ORCA TS steps follow the rotating dihedral (TS_Mode) and optionally recompute the Hessian."""

    def _frozen(self, tmp_path: Path, step: dict, recalc_hess: int | None = None,
                ts_mode: bool = True) -> dict:
        """Build a frozen protocol from one step and return it as a dict."""
        protocol_file = tmp_path / "p.json"
        protocol_file.write_text(json.dumps({"0": step}))
        result = EnAnRunner._build_frozen_protocol(
            str(protocol_file), str(tmp_path), [4, 0, 5, 6], recalc_hess=recalc_hess, ts_mode=ts_mode
        )
        return json.loads(Path(result).read_text())

    def test_orca_ts_step_gets_ts_mode(self, tmp_path: Path) -> None:
        """Add TS_Mode with the 0-based dihedral to the ORCA TS step only."""
        data = self._frozen(tmp_path, {"opt": True, "functional": "r2scan-3c"})
        assert "TS_Mode {D 4 0 5 6} end" in data["1"]["add_input"]
        assert "Recalc_Hess" not in data["1"]["add_input"]
        assert "TS_Mode" not in data["0"].get("add_input", "")      # constrained step untouched

    def test_ts_mode_off_by_default(self, tmp_path: Path) -> None:
        """Without ts_mode, add only Recalc_Hess (or nothing)."""
        assert "add_input" not in self._frozen(tmp_path, {"opt": True}, ts_mode=False)["1"]
        add = self._frozen(tmp_path, {"opt": True}, recalc_hess=3, ts_mode=False)["1"]["add_input"]
        assert "Recalc_Hess 3" in add and "TS_Mode" not in add

    def test_recalc_hess(self, tmp_path: Path) -> None:
        """Add Recalc_Hess N when requested, keeping the user's add_input."""
        data = self._frozen(tmp_path, {"opt": True, "add_input": "\n%geom maxstep 0.05 end\n"}, recalc_hess=5)
        add = data["1"]["add_input"]
        assert add.startswith("\n%geom maxstep 0.05 end\n")
        assert "Recalc_Hess 5" in add and "TS_Mode {D 4 0 5 6} end" in add

    @pytest.mark.parametrize("calc", ["aimnet", "uma", "gaussian", "nwchem"])
    def test_other_calculators_untouched(self, tmp_path: Path, calc: str) -> None:
        """Leave non-ORCA steps alone (no TS_Mode in Gaussian; ML optimisers ignore it)."""
        data = self._frozen(tmp_path, {"opt": True, "calculator": calc}, recalc_hess=5)
        assert "add_input" not in data["1"]

    def test_user_ts_mode_not_repeated(self, tmp_path: Path) -> None:
        """Do not add a second TS_Mode when the protocol already has one."""
        user = "\n%geom TS_Mode {B 1 2} end end\n"
        data = self._frozen(tmp_path, {"opt": True, "add_input": user})
        assert data["1"]["add_input"] == user

    def test_inject_ts(self, tmp_path: Path) -> None:
        """Apply TS_Mode in the non-frozen TS protocol too."""
        protocol_file = tmp_path / "p.json"
        protocol_file.write_text(json.dumps({"0": {"opt": True}, "1": {"opt": False}}))
        result = EnAnRunner._inject_ts(str(protocol_file), str(tmp_path), [1, 2, 3, 4], 10)
        data = json.loads(Path(result).read_text())
        assert "TS_Mode {D 1 2 3 4} end" in data["0"]["add_input"]
        assert "Recalc_Hess 10" in data["0"]["add_input"]
        assert "add_input" not in data["1"]
