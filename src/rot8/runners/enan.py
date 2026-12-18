"""Runner for ensemble-analyzer optimization and PCA steps."""

import os
import sys
import json
import argparse
from typing import Any

from rot8.runners._workdir import work_in_dir

import ensemble_analyzer.launch as enan_launch
from ensemble_analyzer.cli.clustering import main as run_pca_cli


class EnAnRunner:
    """Runner wrapping ensemble-analyzer optimisation and PCA workflows.

    Handles protocol injection (TS, frozen), argument building, and the
    sys.argv monkeypatch required to call ensemble-analyzer's internal CLI.

    Attributes:
        base_args: Parsed rot8 command-line arguments.

    """

    def __init__(self, base_args: argparse.Namespace) -> None:
        """Initialize the runner.

        Args:
            base_args: Parsed rot8 command-line arguments.

        """
        self.base_args = base_args

    @staticmethod
    def _is_opt_step(step: object) -> bool:
        """Check whether a protocol step is an optimization step.

        Args:
            step: Protocol step value.

        Returns:
            True if the step is a dict with a truthy ``opt`` field.

        """
        return bool(isinstance(step, dict) and step.get("opt"))

    @staticmethod
    def _load_protocol(path: str) -> dict[str, Any]:
        """Load a protocol JSON file.

        Args:
            path: Path to the protocol JSON.

        Returns:
            Protocol steps keyed by step index.

        """
        with open(path) as f:
            protocol: dict[str, Any] = json.load(f)
            return protocol

    @staticmethod
    def _dump_protocol(protocol: dict[str, Any], outdir: str, name: str) -> str:
        """Write a protocol to a JSON file.

        Args:
            protocol: Protocol steps keyed by step index.
            outdir: Output directory.
            name: Output file name.

        Returns:
            Path to the written protocol file.

        """
        out_path = os.path.join(outdir, name)
        with open(out_path, "w") as f:
            json.dump(protocol, f, indent=4)
        return out_path

    @staticmethod
    def _add_ts_mode(step: dict[str, Any], dihedral: list[int] | None, recalc_hess: int | None) -> None:
        """Make an ORCA OptTS step follow the rotating dihedral.

        Adds ``%geom TS_Mode {D i j k l} end`` (and ``Recalc_Hess N`` when given) to the
        step's ``add_input``, so that the optimiser maximises along the j-k torsion instead
        of the lowest Hessian eigenmode, which may belong to another soft motion. ORCA only
        (the default EnAn calculator): Gaussian has no mode-following by internal coordinate,
        and other calculators are left untouched. Indices are 0-based, as rot8's ``-d`` and
        ORCA. Keys already set by the user in ``add_input`` are not repeated.

        Args:
            step: TS optimisation step of the protocol, modified in place.
            dihedral: Four-atom dihedral [i, j, k, l] (0-based), or None to skip TS_Mode.
            recalc_hess: Recompute the exact Hessian every N OptTS cycles, or None.

        """
        if str(step.get("calculator", "orca")).lower() != "orca":
            return
        add_input = step.get("add_input") or ""
        low = add_input.lower()
        lines = []
        if dihedral is not None and "ts_mode" not in low:
            lines.append("  TS_Mode {D " + " ".join(str(int(a)) for a in dihedral) + "} end")
        if recalc_hess and "recalc_hess" not in low:
            lines.append(f"  Recalc_Hess {int(recalc_hess)}")
        if lines:
            step["add_input"] = add_input + "\n%geom\n" + "\n".join(lines) + "\nend\n"

    @staticmethod
    def _inject_ts(protocol_path: str, outdir: str, dihedral: list[int] | None = None,
                   recalc_hess: int | None = None) -> str:
        """Inject ``"ts": true`` and ``"no_prune": true`` into every opt step of the protocol.

        With ``dihedral`` (and ``recalc_hess``), ORCA steps also follow the rotating dihedral
        (see :meth:`_add_ts_mode`).

        Args:
            protocol_path: Path to the original protocol JSON.
            outdir: Output directory for the TS protocol.
            dihedral: Four-atom dihedral [i, j, k, l] (0-based) for ORCA TS_Mode, or None.
            recalc_hess: ORCA Recalc_Hess interval, or None.

        Returns:
            Path to the ``protocol_ts.json`` file.

        """
        protocol = EnAnRunner._load_protocol(protocol_path)
        for step in protocol.values():
            if EnAnRunner._is_opt_step(step):
                step["ts"] = True
                step["no_prune"] = True
                EnAnRunner._add_ts_mode(step, dihedral, recalc_hess)
        return EnAnRunner._dump_protocol(protocol, outdir, "protocol_ts.json")

    @staticmethod
    def _build_frozen_protocol(
        protocol_path: str, outdir: str, dihedral: list[int], fix_type: str = "dihedral",
        recalc_hess: int | None = None, ts_mode: bool = False,
    ) -> str:
        """Build a frozen protocol with constrained + TS steps for each original opt step.

        Each original opt step is replaced by two steps:
        - a constrained optimisation with the dihedral/atoms fixed and a relaxed fmax
        - a TS optimisation with ``"ts": true``

        Both steps carry ``"no_prune": true``: the TS candidates come from different
        paths, and an energy window would keep the paths that never rotated (lowest
        energy) and drop the real barriers.

        Args:
            protocol_path: Path to the original protocol JSON.
            outdir: Output directory for the frozen protocol.
            dihedral: Four-atom dihedral indices [i, j, k, l] for the constraint.
            fix_type: ``"dihedral"`` freezes the dihedral angle, ``"atom"`` freezes individual atoms.
            recalc_hess: ORCA Recalc_Hess interval for the TS steps, or None.
            ts_mode: ORCA TS steps follow the dihedral (TS_Mode, see :meth:`_add_ts_mode`).

        Returns:
            Path to the frozen protocol file.

        """
        protocol = EnAnRunner._load_protocol(protocol_path)
        new_protocol: dict[str, Any] = {}
        idx = 0
        freeze_constraints = [[i] for i in dihedral] if fix_type == "atom" else [dihedral]
        for step in protocol.values():
            if EnAnRunner._is_opt_step(step):
                orig_fmax = step.get("fmax", 0.05)
                constrained = dict(step)
                constrained.pop("ts", None)
                existing = constrained.get("constraints", [])
                constrained["constraints"] = existing + freeze_constraints
                constrained["fmax"] = orig_fmax * 1.25
                constrained["no_prune"] = True
                new_protocol[str(idx)] = constrained
                idx += 1
                ts_step = dict(step)
                ts_step["ts"] = True
                ts_step["maxiter"] = 1000
                ts_step["no_prune"] = True
                EnAnRunner._add_ts_mode(ts_step, dihedral if ts_mode else None, recalc_hess)
                new_protocol[str(idx)] = ts_step
                idx += 1
            else:
                new_protocol[str(idx)] = step
                idx += 1
        return EnAnRunner._dump_protocol(new_protocol, outdir, "protocol_frozen.json")

    def _build_enan_args(self, ensemble: str, protocol: str, mode: str) -> list[str]:
        """Build the argument list for ensemble_analyzer launch.

        Args:
            ensemble: Path to the ensemble XYZ file.
            protocol: Path to the protocol JSON.
            mode: Mode identifier (``"min"``, ``"ts"``, or ``"frozen"``)
                used for the log file name.

        Returns:
            List of CLI arguments.

        """
        args = [
            "ensemble_analyzer",
            "-e", ensemble,
            "-p", protocol,
            "-o", f"enan_{mode}.log",
            "-cpu", str(self.base_args.cpu),
            "--definition", "4",
        ]
        if self.base_args.disable_color:
            args.append("--disable-color")
        if not self.base_args.exclude_H:
            args.append("--exclude-H")
        return args

    def optimize(self, ensemble: str, protocol: str, output_dir: str, mode: str = "min") -> str:
        """Run ensemble-analyzer optimisation in *output_dir*.

        Depending on *mode*, the protocol is modified before launch:
        ``"ts"`` injects TS flags, ``"frozen"`` builds a two-step
        constrained + TS protocol, and ``"min"`` uses the protocol as-is.

        Args:
            ensemble: Path to the ensemble XYZ file.
            protocol: Path to the protocol JSON.
            output_dir: Working directory for the optimisation.
            mode: One of ``"min"``, ``"ts"``, or ``"frozen"``.

        Returns:
            Path to the final ensemble XYZ.

        """
        abs_ensemble = os.path.abspath(ensemble)
        abs_protocol = os.path.abspath(protocol)
        abs_outdir = os.path.abspath(output_dir)

        ts_mode = bool(getattr(self.base_args, "ts_mode", False))
        recalc_hess = getattr(self.base_args, "recalc_hess", None)
        with work_in_dir(abs_outdir):
            if mode == "ts":
                abs_protocol = self._inject_ts(abs_protocol, ".", self.base_args.dihedral if ts_mode else None,
                                               recalc_hess)
            elif mode == "frozen":
                abs_protocol = self._build_frozen_protocol(abs_protocol, ".", self.base_args.dihedral,
                                                           self.base_args.fix, recalc_hess, ts_mode)

            enan_args = self._build_enan_args(abs_ensemble, abs_protocol, mode)
            old_argv = sys.argv
            sys.argv = enan_args
            try:
                enan_launch.main()
            finally:
                sys.argv = old_argv

        return os.path.join(abs_outdir, "final_ensemble.xyz")

    def run_pca(self, ensembles: list[str], output_dir: str) -> str:
        """Run PCA clustering on a list of ensemble XYZ files.

        Combines all ensembles into a single XYZ file, then invokes the
        ensemble-analyzer PCA CLI.

        Args:
            ensembles: List of paths to ensemble XYZ files.
            output_dir: Working directory for the PCA.

        Returns:
            Path to the clustered XYZ output.

        """
        abs_ensembles = [os.path.abspath(e) for e in ensembles]
        abs_outdir = os.path.abspath(output_dir)

        with work_in_dir(abs_outdir):
            combined_xyz = "combined_ensembles.xyz"
            with open(combined_xyz, "w") as outfile:
                for f in abs_ensembles:
                    with open(f) as infile:
                        data = infile.read().rstrip("\n")
                    if data:
                        outfile.write(data)
                        outfile.write("\n")

            cli_args = ['clustering.py', combined_xyz, "--title", "Final Orchestrator PCA", "--no-legend"]
            if not self.base_args.exclude_H:
                cli_args.append("--no-H")

            old_argv = sys.argv
            sys.argv = cli_args
            try:
                run_pca_cli()
            finally:
                sys.argv = old_argv

        return os.path.join(abs_outdir, "clustered.xyz")
