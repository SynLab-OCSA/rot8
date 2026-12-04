"""Unit tests for the pure helpers of the ChimeraX rotobond GUI."""

import datetime
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from ase import Atoms
from ase.io import read

from rot8.chimerax import chimerax_rotobond as cx

# Butane: C0-C1-C2-C3 backbone, anti conformation, plus a few hydrogens.
BUTANE_EL = ["C", "C", "C", "C", "H", "H"]
BUTANE_XYZ = [
    [1.0, 1.0, 0.0],
    [0.0, 0.0, 0.0],
    [0.0, -1.5, 0.0],
    [-1.0, -2.5, 0.0],
    [1.8, 0.5, 0.0],
    [-1.8, -2.0, 0.0],
]
BUTANE_BONDS = [(0, 1), (1, 2), (2, 3), (0, 4), (3, 5)]


class TestXyz:
    """XYZ export."""

    def test_format_roundtrip_with_ase(self, tmp_path: Path) -> None:
        """A written file is read back by ASE with the same atoms and coordinates."""
        path = cx.write_xyz(tmp_path / "in.xyz", BUTANE_EL, BUTANE_XYZ, "butane\nmodel")
        atoms = read(path)
        assert atoms.get_chemical_symbols() == BUTANE_EL
        assert atoms.positions.ravel().tolist() == pytest.approx([c for xyz in BUTANE_XYZ for c in xyz])
        assert path.read_text().splitlines()[1] == "butane model"

    def test_length_mismatch(self) -> None:
        """Mismatched element and coordinate counts are rejected."""
        with pytest.raises(ValueError):
            cx.format_xyz(["C"], [])

    def test_empty(self) -> None:
        """An empty model is rejected."""
        with pytest.raises(ValueError):
            cx.format_xyz([], [])


def test_atom_indices_are_zero_based() -> None:
    """Indices follow the order of the full atom list."""
    atoms = ["a", "b", "c", "d", "e"]
    assert cx.atom_indices(atoms, ["c", "a", "e", "b"]) == [2, 0, 4, 1]
    with pytest.raises(ValueError):
        cx.atom_indices(atoms, ["z"])


class TestDihedral:
    """Dihedral angle."""

    @pytest.mark.parametrize("angle", [0.0, 37.0, 90.0, 120.0, 179.0, 180.0, -60.0, -150.0])
    def test_matches_ase(self, angle: float) -> None:
        """The value agrees with ASE (which reports 0..360) for many angles."""
        atoms = Atoms("C4", positions=[[1, 1, 0], [0, 0, 0], [0, -1.5, 0], [-1, -2.5, 0]])
        atoms.set_dihedral(0, 1, 2, 3, angle % 360, indices=[3])
        ours = cx.dihedral_deg(*atoms.positions)
        assert ours % 360 == pytest.approx(atoms.get_dihedral(0, 1, 2, 3) % 360, abs=1e-6)
        assert -180 < ours <= 180

    def test_sign_convention(self) -> None:
        """Clockwise rotation viewed along j->k is positive (IUPAC)."""
        assert cx.dihedral_deg((1, 0, 0), (0, 0, 0), (0, 1, 0), (0, 1, 1)) == pytest.approx(-90.0)

    def test_collinear(self) -> None:
        """Collinear atoms raise."""
        with pytest.raises(ValueError):
            cx.dihedral_deg((0, 0, 0), (1, 0, 0), (2, 0, 0), (3, 1, 0))


class TestValidation:
    """Dihedral chain validation."""

    def test_valid_chain(self) -> None:
        """Butane C-C-C-C is a valid rotatable dihedral."""
        adj = cx.adjacency(6, BUTANE_BONDS)
        assert cx.validate_dihedral([0, 1, 2, 3], adj) == []
        assert cx.validate_dihedral([4, 0, 1, 2], adj) == []

    def test_not_four(self) -> None:
        """Fewer than four atoms are rejected."""
        assert cx.validate_dihedral([0, 1, 2], cx.adjacency(6, BUTANE_BONDS))

    def test_duplicates(self) -> None:
        """Repeated atoms are rejected."""
        assert "distinct" in cx.validate_dihedral([0, 1, 1, 2], cx.adjacency(6, BUTANE_BONDS))[0]

    def test_unbonded(self) -> None:
        """Non-consecutive bonds are reported by name."""
        errors = cx.validate_dihedral([0, 2, 1, 3], cx.adjacency(6, BUTANE_BONDS))
        assert any("i–j" in e for e in errors)

    def test_ring_bond(self) -> None:
        """A central bond inside a ring (cyclobutane + substituents) is rejected."""
        bonds = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 0), (5, 1)]
        adj = cx.adjacency(6, bonds)
        assert cx.bond_in_ring(adj, 0, 1)
        assert not cx.bond_in_ring(adj, 4, 0)
        assert "ring" in cx.validate_dihedral([4, 0, 1, 5], adj)[0]


class TestCommand:
    """Command and environment construction."""

    def test_defaults(self) -> None:
        """The default command matches the rotobond CLI options."""
        cmd = cx.build_command("/py", "input.xyz", [0, 1, 2, 3], {})
        assert cmd[:4] == ["/py", "-c", "from rotobond.cli import main; main()", "input.xyz"]
        assert cmd[4:9] == ["-i", "0", "1", "2", "3"]
        assert "--solvent" not in cmd and "--extend" not in cmd
        joined = " ".join(cmd)
        assert "-a 180 -im 6 --path-method neb --engine tblite --method GFN2-xTB" in joined
        assert "--charge 0 -m 1 --cpu 8 --fmax-ci 0.15 --fmax-prerelax 0.5" in joined

    def test_options(self) -> None:
        """Solvent and extend are added only when set."""
        cmd = cx.build_command("/py", "in.xyz", [3, 2, 1, 0],
                               {"solvent": "water", "extend": True, "angle": 120, "path_method": "scan"})
        assert cmd[cmd.index("--solvent") + 1] == "water"
        assert cmd[-1] == "--extend"
        assert cmd[cmd.index("-a") + 1] == "120"
        assert cmd[cmd.index("--path-method") + 1] == "scan"

    def test_command_is_accepted_by_rotobond_parser(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The built argv parses with the real rotobond argument parser."""
        pa = importlib.import_module("rotobond.parse_arguments")

        monkeypatch.setattr(pa, "get_dynamic_methods", lambda: {"tblite": ["GFN2-xTB"]})
        cmd = cx.build_command("/py", "in.xyz", [0, 1, 2, 3], {"solvent": "water", "extend": True})
        monkeypatch.setattr(sys, "argv", ["rotobond", *cmd[3:]])
        args = pa.parse_arguments()
        assert args.dihedral_indices == [0, 1, 2, 3]
        assert args.engine == "tblite" and args.method == "GFN2-xTB"
        assert args.solvent == "water" and args.extend

    def test_extra_env(self) -> None:
        """KEY=VALUE parsing skips blanks and comments and round-trips."""
        env = cx.parse_extra_env("A=1\n\n# c\n B = x=y \n")
        assert env == {"A": "1", "B": "x=y"}
        assert cx.parse_extra_env(cx.format_extra_env(env)) == env
        with pytest.raises(ValueError):
            cx.parse_extra_env("NOEQUALS")

    def test_build_env(self) -> None:
        """Models dir and extras are exported; ChimeraX Python vars are dropped."""
        env = cx.build_env({"PATH": "/bin", "PYTHONHOME": "/cx"}, "~/m", {"X": "1"})
        assert env["ENAN_MODELS_DIR"] == str(Path("~/m").expanduser())
        assert env["PYTHONUNBUFFERED"] == "1" and env["X"] == "1" and env["PATH"] == "/bin"
        assert "PYTHONHOME" not in env
        assert "ENAN_MODELS_DIR" not in cx.build_env({}, "")


class TestProbe:
    """Environment probe."""

    INFO = {
        "python": "3.12.1",
        "modules": {"rotobond": True, "tblite": False},
        "methods": {"tblite": ["GFN2-xTB"], "mace": ["<no models found>"], "aimnet": ["a.pt"]},
    }

    def test_parse_ignores_noise(self) -> None:
        """The probe line is found among other output."""
        out = "warning\nROTOBOND_PROBE " + json.dumps(self.INFO) + "\n"
        assert cx.parse_probe_output(out) == self.INFO

    def test_parse_errors(self) -> None:
        """Missing or broken probe lines raise."""
        with pytest.raises(ValueError):
            cx.parse_probe_output("nothing")
        with pytest.raises(ValueError):
            cx.parse_probe_output("ROTOBOND_PROBE {bad")

    def test_scan_engines(self, tmp_path: Path) -> None:
        """Weights are read per engine with the same rules as rotobond."""
        for rel in ("aimnet/a.jpt", "aimnet/b.pt", "mace/m.model", "mace/n.pt", "mace/skip.txt",
                    "uma/u.pt", "fairchem/f.pt", "orb/o.ckpt"):
            (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / rel).write_text("")
        assert cx.scan_engine_methods("tblite", tmp_path) == ["GFN1-xTB", "GFN2-xTB", "IPEA1-xTB"]
        assert cx.scan_engine_methods("aimnet", tmp_path) == ["a", "b.pt"]
        assert cx.scan_engine_methods("mace", tmp_path) == ["m.model", "n.pt"]
        assert cx.scan_engine_methods("uma", tmp_path) == ["f.pt", "u.pt"]
        assert cx.scan_engine_methods("fairchem", tmp_path) == ["f.pt", "u.pt"]
        assert cx.scan_all_methods(tmp_path / "empty") == {
            "tblite": ["GFN1-xTB", "GFN2-xTB", "IPEA1-xTB"], "aimnet": [], "mace": [], "uma": [], "fairchem": []}

    def test_scan_matches_rotobond(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """For engines with weights, the scan equals rotobond's get_dynamic_methods."""
        from rotobond.managers.config import get_dynamic_methods

        for rel in ("aimnet/a.jpt", "mace/m.model", "uma/u.pt"):
            (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / rel).write_text("")
        monkeypatch.setenv("ENAN_MODELS_DIR", str(tmp_path))
        expected = get_dynamic_methods()
        ours = cx.scan_all_methods(tmp_path)
        assert {e: sorted(m) for e, m in expected.items()} == {e: m for e, m in ours.items() if m}

    def test_resolve_models_dir(self) -> None:
        """GUI folder wins, then ENAN_MODELS_DIR, ROT8_MODELS_DIR, then the default."""
        assert cx.resolve_models_dir("~/w", {"ENAN_MODELS_DIR": "/e"}) == Path("~/w").expanduser()
        assert cx.resolve_models_dir("", {"ENAN_MODELS_DIR": "/e", "ROT8_MODELS_DIR": "/r"}) == Path("/e")
        assert cx.resolve_models_dir("", {"ROT8_MODELS_DIR": "/r"}) == Path("/r")
        assert cx.resolve_models_dir("", {}) == Path.home() / ".ensemble_analyzer" / "models"

    def test_report_flags_missing_tblite(self) -> None:
        """The report marks missing modules and the tblite mismatch."""
        report = cx.probe_report(self.INFO)
        assert "MISSING  tblite" in report and "not installed" in report

    def test_probe_runs_in_current_python(self) -> None:
        """The probe script runs and returns JSON (here with the test interpreter)."""
        proc = subprocess.run(cx.probe_command(sys.executable), capture_output=True, text=True,
                              env=cx.build_env(os.environ), timeout=120)
        info = cx.parse_probe_output(proc.stdout)
        assert info["modules"]["ase"] is True
        assert "methods" in info or "methods_error" in info

    def test_detect_pythons(self, tmp_path: Path) -> None:
        """Base and envs interpreters are found."""
        for prefix in (tmp_path, tmp_path / "envs" / "rot"):
            (prefix / "bin").mkdir(parents=True)
            (prefix / "bin" / "python").write_text("")
        found = cx.detect_pythons([str(tmp_path), str(tmp_path / "missing")])
        assert found == [str(tmp_path / "bin" / "python"), str(tmp_path / "envs" / "rot" / "bin" / "python")]


class TestResults:
    """Log parsing and result table."""

    LOG = ("\x1b[32m[JOB 000] CONVERGED. TS Energy: -1234.5678 eV\x1b[0m\n"
           "[JOB 001] FAILED. Error: SCF did not converge\n")

    def test_parse(self) -> None:
        """Energies and failures are parsed through ANSI colours."""
        assert cx.parse_job_results(self.LOG) == {0: -1234.5678}
        assert cx.parse_job_failures(self.LOG) == {1: "SCF did not converge"}

    def test_reactant_energy(self) -> None:
        """Both converged and non-converged reactant lines are parsed; the last wins."""
        text = ("\x1b[32mOptimized: Reactant        in 1.20s | E =  -10.5000 eV\x1b[0m\n"
                "Optimized: Product         in 1.00s | E =   -9.0000 eV\n")
        assert cx.parse_reactant_energy(text) == -10.5
        nc = "Not converged: Reactant    after 200 steps (fmax = 0.05 eV/Å) in 3.00s | E =  -11.0000 eV\n"
        assert cx.parse_reactant_energy(text + nc) == -11.0
        assert cx.parse_reactant_energy("Optimized: Reactant        in 1.20s\n") is None

    def test_collect_and_rows(self, tmp_path: Path) -> None:
        """Barriers are TS - reactant of the same conformer, in kcal/mol."""
        for i, e_r, e_ts in ((0, -10.5, -10.0), (2, -10.4, -10.1), (3, None, -10.05)):
            (tmp_path / f"conf_{i:03d}").mkdir()
            reac = f"Optimized: Reactant        in 1.00s | E = {e_r:10.4f} eV\n" if e_r is not None else ""
            (tmp_path / f"conf_{i:03d}" / f"rotobond_{i}.out").write_text(
                reac + f"[JOB {i:03d}] CONVERGED. TS Energy: {e_ts} eV\n")
        energies, failures, reactants = cx.collect_results(tmp_path)
        assert energies == {0: -10.0, 2: -10.1, 3: -10.05} and failures == {}
        assert reactants == {0: -10.5, 2: -10.4}
        assert cx.run_summary(tmp_path / "missing")["barrier_kcal"] is None

    def test_run_summary(self, tmp_path: Path) -> None:
        """The single conformer conf_000 gives the barrier, path and failure."""
        conf = tmp_path / "conf_000"
        conf.mkdir()
        log = conf / "rotobond_0.out"
        log.write_text("Optimized: Reactant        in 1.00s | E =   -10.5000 eV\n")
        r = cx.run_summary(tmp_path)
        assert r["reactant_ev"] == -10.5 and r["ts_ev"] is None and r["barrier_kcal"] is None
        log.write_text(log.read_text() + "[JOB 000] CONVERGED. TS Energy: -10.0000 eV\n")
        (conf / "initial_path.xyz").write_text("")
        r = cx.run_summary(tmp_path)
        assert r["barrier_kcal"] == pytest.approx(0.5 * cx.EV_TO_KCAL)
        assert r["path"] == conf / "initial_path.xyz" and r["failure"] is None
        log.write_text("[JOB 000] FAILED. Error: boom\n")
        assert cx.run_summary(tmp_path)["failure"] == "boom"

    def test_reactant_line_matches_rotobond_logger(self) -> None:
        """The regex matches the exact string the rotobond logger produces."""
        label, elapsed, energy = "Reactant", 1.234, -1234.56789
        line = f"Optimized: {label:<15} in {elapsed:.2f}s | E = {energy:>10.4f} eV"
        assert cx.parse_reactant_energy(line) == pytest.approx(-1234.5679)

    def test_run_dir_name(self) -> None:
        """Run folders are timestamped."""
        assert cx.run_dir_name(datetime.datetime(2026, 1, 2, 3, 4, 5)) == "rotobond_20260102_030405"


class TestSettings:
    """Settings persistence."""

    def test_defaults_when_missing(self, tmp_path: Path) -> None:
        """A missing or corrupt file yields the defaults."""
        assert cx.load_settings(tmp_path / "none.json") == cx.DEFAULT_SETTINGS
        bad = tmp_path / "bad.json"
        bad.write_text("{")
        assert cx.load_settings(bad) == cx.DEFAULT_SETTINGS

    def test_roundtrip_and_merge(self, tmp_path: Path) -> None:
        """Saved values come back; unknown keys are dropped; missing params defaulted."""
        path = tmp_path / "s.json"
        path.write_text(json.dumps({"python": "/py", "junk": 1, "last_params": {"angle": 120, "bad": 0}}))
        s = cx.load_settings(path)
        assert s["python"] == "/py" and "junk" not in s
        assert s["last_params"]["angle"] == 120 and "bad" not in s["last_params"]
        assert s["last_params"]["images"] == 6
        cx.save_settings(s, path)
        assert cx.load_settings(path) == s

    def test_defaults_not_mutated(self, tmp_path: Path) -> None:
        """Loading returns a copy, not the module defaults."""
        s = cx.load_settings(tmp_path / "none.json")
        s["last_params"]["angle"] = 1.0
        assert cx.DEFAULT_PARAMS["angle"] == 180.0


MOLDEN = """[Molden Format]
[Geometries] (XYZ)
2

H        0.000000       0.000000       0.000000
H        0.740000       0.000000       0.000000
2

H        0.000000       0.000000       0.000000
H        0.900000       0.000000       0.000000
[GEOCONV]
energy
0.0
3.5
max-force
0.1
0.2
"""


class TestPathFiles:
    """Optimized path lookup and pyGSM conversion."""

    def test_find_by_method_and_priority(self, tmp_path: Path) -> None:
        """Each method has its file; inference prefers gsm, then neb, then scan."""
        assert cx.find_path_file(tmp_path) is None
        (tmp_path / "initial_path.xyz").write_text("")
        assert cx.find_path_file(tmp_path).name == "initial_path.xyz"
        (tmp_path / "non_converged_MEP.xyz").write_text("")
        assert cx.find_path_file(tmp_path).name == "non_converged_MEP.xyz"
        (tmp_path / "converged_MEP.xyz").write_text("")
        assert cx.find_path_file(tmp_path).name == "converged_MEP.xyz"
        assert cx.find_path_file(tmp_path, "scan").name == "initial_path.xyz"
        (tmp_path / "opt_converged_000.xyz").write_text("")
        assert cx.find_path_file(tmp_path).name == "opt_converged_000.xyz"

    def test_molden_to_xyz_readable_by_ase(self, tmp_path: Path) -> None:
        """The converted string is a valid multi-frame XYZ with energies in comments."""
        out = tmp_path / "p.xyz"
        out.write_text(cx.molden_to_xyz(MOLDEN))
        frames = read(out, index=":")
        assert len(frames) == 2
        assert frames[1].get_distance(0, 1) == pytest.approx(0.9)
        assert out.read_text().splitlines()[1] == "node 0 E_rel=0.0"
        with pytest.raises(ValueError):
            cx.molden_to_xyz("[Molden Format]\n[Geometries] (XYZ)\n[GEOCONV]\n")

    def test_molden_written_by_pygsm(self, tmp_path: Path) -> None:
        """Conversion works on a file produced by pyGSM's own writer."""
        manage_xyz = pytest.importorskip("pyGSM.utilities.manage_xyz")
        src = tmp_path / "opt_converged_000.xyz"
        geoms = [[["C", 0.0, 0.0, float(k)], ["O", 1.2, 0.0, float(k)]] for k in range(3)]
        manage_xyz.write_molden_geoms(str(src), geoms, [0.0, 1.0, 0.5], [0.1] * 3, [0.0] * 3)
        target = cx.openable_path_file(src)
        assert target.name == "gsm_path.xyz"
        assert len(read(target, index=":")) == 3

    def test_openable_passthrough_and_convert(self, tmp_path: Path) -> None:
        """Plain XYZ is returned as is; Molden is converted next to it."""
        plain = tmp_path / "initial_path.xyz"
        plain.write_text("1\n\nH 0 0 0\n")
        assert cx.openable_path_file(plain) == plain
        gsm = tmp_path / "opt_converged_000.xyz"
        gsm.write_text(MOLDEN)
        assert cx.openable_path_file(gsm) == tmp_path / "gsm_path.xyz"
        assert (tmp_path / "gsm_path.xyz").read_text().startswith("2\nnode 0")


class TestProfile:
    """Path energy profile for the plot."""

    def test_sidecar_written_by_rotobond(self, tmp_path: Path) -> None:
        """The rotobond sidecar (eV) becomes kcal/mol relative to the first image."""
        from rotobond.utils.path_energies import save_path_energies

        xyz = tmp_path / "converged_MEP.xyz"
        xyz.write_text("")
        save_path_energies(xyz, [-10.0, -9.9, -9.95])
        prof = cx.path_profile(xyz)
        assert prof == pytest.approx([0.0, 0.1 * cx.EV_TO_KCAL, 0.05 * cx.EV_TO_KCAL])

    def test_molden_profile(self, tmp_path: Path) -> None:
        """The pyGSM energies (kcal/mol) are used as is, shifted to the first node."""
        f = tmp_path / "opt_converged_000.xyz"
        f.write_text(MOLDEN)
        assert cx.path_profile(f) == [0.0, 3.5]
        assert cx.molden_energies("no block") == []

    def test_missing(self, tmp_path: Path) -> None:
        """No sidecar and plain XYZ: no profile."""
        f = tmp_path / "initial_path.xyz"
        f.write_text("1\n\nH 0 0 0\n")
        assert cx.path_profile(f) is None
        assert cx.path_profile(tmp_path / "nope.xyz") is None
