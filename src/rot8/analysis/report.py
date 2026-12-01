"""Report generation for rot8 GS/TS rotational barrier searches."""

from __future__ import annotations

import os
import glob
import re
import json
import numpy as np
from numpy.typing import NDArray
from tabulate import tabulate
from typing import TYPE_CHECKING, Any, TypedDict, Unpack

from rot8.analysis.thermo import recompute_energy_record

if TYPE_CHECKING:
    from rot8.logger import OrchestratorLogger

EH_TO_KCAL = 627.509469
R_KCAL = 1.98720425864083e-3
DEFAULT_TEMP = 298.15
DEFAULT_PRESSURE = 101.325
DEFAULT_CUT_OFF = 100.0
DEFAULT_ALPHA = 4
FMT_REL = ".2f"
FMT_EH = ".8f"

#: Per-folder statistics: ``"nconf"`` (int) plus one dict of arrays and
#: floats per property (``"E"``, ``"E+ZPVE"``, ``"H"``, ``"G"``).
FolderStats = dict[str, Any]


class RRHOKwargs(TypedDict, total=False):
    """Optional thermochemistry settings forwarded to :class:`ReportGenerator`."""

    rrho: bool
    pressure: float
    cut_off: float
    alpha: int
    linear: bool
    mult: int


def _parse_checkpoint(content: str) -> dict[str, Any]:
    """Parse a checkpoint JSON string, handling non-standard formats.

    Tries standard JSON first, then falls back to fixing unquoted numeric keys
    and JavaScript literals (NaN, Infinity).

    Args:
        content: Raw JSON string from a checkpoint file.

    Returns:
        Parsed dictionary.

    Raises:
        json.JSONDecodeError: If all parsing attempts fail.

    """
    parsed: dict[str, Any]
    try:
        parsed = json.loads(content)
        return parsed
    except json.JSONDecodeError:
        pass
    fixed = re.sub(r'(?<=[{,])\s*(\d+)\s*:', r' "\1":', content)
    try:
        parsed = json.loads(fixed)
        return parsed
    except json.JSONDecodeError:
        pass
    fixed = re.sub(r'\bNaN\b', 'null', fixed)
    fixed = re.sub(r'\bInfinity\b', '1e308', fixed)
    parsed = json.loads(fixed)
    return parsed


def _get_energies(conf: dict[str, Any]) -> dict[str, Any]:
    """Extract the energies dictionary from a conformer record.

    Handles both ``{"energies": {...}}`` and
    ``{"energies": {"data": {...}}}`` formats.

    Args:
        conf: Conformer record from a checkpoint.

    Returns:
        Energies dictionary keyed by protocol step.

    """
    raw: dict[str, Any] = conf.get("energies", {})
    if "data" in raw:
        raw = raw["data"]
    return raw


def _extract(conf: dict[str, Any], prop: str, step: int | None = None) -> float:
    """Extract a thermochemical property from a conformer record.

    Args:
        conf: Conformer record.
        prop: Property name (``"E"``, ``"E+ZPVE"``, ``"H"``, ``"G"``).
        step: Protocol step index. If ``None``, uses the last
            available step.

    Returns:
        Property value, or NaN if unavailable.

    """
    energies = _get_energies(conf)
    if not energies:
        return float("nan")
    if step is not None:
        key = str(step)
        if key not in energies:
            return float("nan")
    else:
        key = max(energies.keys(), key=int)
    rec = energies[key]
    E: float = rec.get("E", float("nan"))
    if prop == "E":
        return E
    if prop == "E+ZPVE":
        zpve = rec.get("zpve", float("nan"))
        return E + zpve if not (np.isnan(E) or np.isnan(zpve)) else float("nan")
    if prop == "H":
        h = rec.get("H", float("nan"))
        return E + h if not (np.isnan(E) or np.isnan(h)) else float("nan")
    if prop == "G":
        g: float = rec.get("G", float("nan"))
        return g
    return float("nan")


def _step_types_from_ts_dir(ts_dir: str) -> list[bool] | None:
    """Determine whether each original protocol step was an optimisation.

    Reads ``protocol_frozen.json`` first, then ``protocol_ts.json`` as
    fallback. For the frozen protocol, the constrained step (which precedes
    a TS step) is counted as an optimising step.

    Args:
        ts_dir: Path to a TS step directory.

    Returns:
        List of booleans (True = opt step) matching the original protocol
        step order, or None if no protocol file is found.

    """
    for fname in ["protocol_frozen.json", "protocol_ts.json"]:
        path = os.path.join(ts_dir, fname)
        if not os.path.isfile(path):
            continue
        with open(path) as f:
            protocol = json.load(f)
        if fname == "protocol_ts.json":
            raw: list[bool] = [isinstance(s, dict) and s.get("opt", False) for s in protocol.values()]
            if not raw:
                raw = [False] * len(protocol)
            return raw
        types: list[bool] = []
        keys = sorted(protocol.keys(), key=int)
        i = 0
        while i < len(keys):
            step = protocol[keys[i]]
            if isinstance(step, dict) and "constraints" in step:
                types.append(True)
                i += 2
            else:
                types.append(False)
                i += 1
        return types
    return None


def _compute_ts_step(orig_types: list[bool], gs_step: int) -> int:
    """Map a GS protocol step to the corresponding TS step index.

    In a frozen protocol each original opt step produces two entries:
    a constrained step followed by a TS step. Non-opt steps map directly.

    Args:
        orig_types: List of booleans indicating which original
            steps are opt steps.
        gs_step: GS protocol step index.

    Returns:
        TS protocol step index.

    """
    opts_before = sum(1 for i in range(gs_step) if orig_types[i])
    if orig_types[gs_step]:
        return gs_step + opts_before + 1
    else:
        return gs_step + opts_before


class ReportGenerator:
    """Generate formatted energy reports from rot8 GS and TS checkpoint data.

    Supports Boltzmann-weighted averages, minima, conformer tables,
    summary tables, and double-entry TS-GS difference tables.

    Attributes:
        workdir: Absolute path to the rot8 working directory.
        temperature: Temperature in K for Boltzmann weighting.
        gs_step: Protocol step index for GS energies.
        ts_step: Protocol step index for TS energies.
        rrho: Whether to recompute thermochemistry via qRRHO.
        pressure: Pressure in kPa for thermochemistry.
        cut_off: qRRHO cut-off frequency in cm\u207b\u00b9.
        alpha: qRRHO damping parameter.
        linear: Whether the molecule is linear.
        mult: Spin multiplicity for electronic entropy.
        gs_dirs: Mapping of GS directory names to absolute paths.
        ts_dirs: Mapping of TS directory names to absolute paths.
        gs_data: Mapping of GS directory names to conformer lists.
        ts_data: Mapping of TS directory names to conformer lists.
        gs_stats: Mapping of GS directory names to computed statistics
            (``None`` for empty folders).
        ts_stats: Mapping of TS directory names to computed statistics
            (``None`` for empty folders).

    """

    PROPERTIES = ["E", "E+ZPVE", "H", "G"]

    def __init__(self, workdir: str, temperature: float = DEFAULT_TEMP,
                 gs_step: int | None = None, ts_step: int | None = None,
                 rrho: bool = False, pressure: float = DEFAULT_PRESSURE,
                 cut_off: float = DEFAULT_CUT_OFF, alpha: int = DEFAULT_ALPHA,
                 linear: bool = False, mult: int = 1) -> None:
        """Initialize the report generator.

        Args:
            workdir: Path to the rot8 working directory.
            temperature: Temperature in K for Boltzmann weighting.
            gs_step: Protocol step index for GS energies (``None`` = last step).
            ts_step: Protocol step index for TS energies (``None`` = mapped
                from ``gs_step`` or last step).
            rrho: Whether to recompute thermochemistry via qRRHO.
            pressure: Pressure in kPa for thermochemistry.
            cut_off: qRRHO cut-off frequency in cm\u207b\u00b9.
            alpha: qRRHO damping parameter.
            linear: Whether the molecule is linear.
            mult: Spin multiplicity for electronic entropy.

        """
        self.workdir = os.path.abspath(workdir)
        self.temperature = temperature
        self.gs_step = gs_step
        self.ts_step = ts_step
        self.rrho = rrho
        self.pressure = pressure
        self.cut_off = cut_off
        self.alpha = alpha
        self.linear = linear
        self.mult = mult
        self.gs_dirs: dict[str, str] = {}
        self.ts_dirs: dict[str, str] = {}
        self.gs_data: dict[str, list[dict[str, Any]]] = {}
        self.ts_data: dict[str, list[dict[str, Any]]] = {}
        self.gs_stats: dict[str, FolderStats | None] = {}
        self.ts_stats: dict[str, FolderStats | None] = {}

    def scan_directories(self) -> None:
        """Scan the workdir for GS and TS step directories containing checkpoint.json."""
        opt_dir = os.path.join(self.workdir, "step_000_GS")
        if os.path.isdir(opt_dir) and os.path.isfile(os.path.join(opt_dir, "checkpoint.json")):
            self.gs_dirs["GS_000_GS"] = opt_dir

        for d in sorted(glob.glob(os.path.join(self.workdir, "step_*"))):
            basename = os.path.basename(d)
            if not os.path.isfile(os.path.join(d, "checkpoint.json")):
                continue
            if basename.endswith("_TS"):
                self.ts_dirs[basename] = d
            elif basename.endswith("_GS") and basename != "step_000_GS":
                self.gs_dirs[basename] = d

    def auto_map_step(self) -> None:
        """Automatically map the GS protocol step to the corresponding TS step.

        Reads the protocol from the TS directory to determine how opt steps
        are expanded in frozen mode.
        """
        if self.gs_step is None:
            return
        if self.ts_step is None:
            self.ts_step = self.gs_step
        if not self.ts_dirs:
            return
        any_dir = next(iter(self.ts_dirs.values()))
        types = _step_types_from_ts_dir(any_dir)
        if types is None:
            return
        if self.gs_step >= len(types):
            return
        self.ts_step = _compute_ts_step(types, self.gs_step)

    @staticmethod
    def load_checkpoint(path: str) -> list[dict[str, Any]]:
        """Load conformer records from a checkpoint JSON file.

        Prefers ``.checkpoint_filtered.json`` (written by TSChecker) over
        the original ``checkpoint.json``.

        Args:
            path: Path to the checkpoint directory containing
                ``checkpoint.json``.

        Returns:
            List of active conformer records, sorted by key.

        """
        fpath = os.path.join(path, ".checkpoint_filtered.json")
        if not os.path.isfile(fpath):
            fpath = os.path.join(path, "checkpoint.json")
        if not os.path.isfile(fpath):
            return []
        try:
            with open(fpath) as f:
                data = _parse_checkpoint(f.read())
        except Exception:
            return []
        return [data[k] for k in sorted(data.keys(), key=int) if data[k].get("active", True)]

    def extract_property(self, conf: dict[str, Any], prop: str, step: int | None = None) -> float:
        """Extract a property from a conformer at the given protocol step.

        Args:
            conf: Conformer record.
            prop: Property name.
            step: Protocol step index (default: ``self.gs_step``).

        Returns:
            Property value or NaN.

        """
        if step is None:
            step = self.gs_step
        return _extract(conf, prop, step=step)

    def get_properties(
        self, conformers: list[dict[str, Any]], prop: str, step: int | None = None,
    ) -> NDArray[np.float64]:
        """Get a property array across all conformers.

        Args:
            conformers: List of conformer records.
            prop: Property name.
            step: Protocol step index (default: ``self.gs_step``).

        Returns:
            NumPy array of property values.

        """
        return np.array([self.extract_property(c, prop, step=step) for c in conformers], dtype=float)

    def compute_weights(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """Compute Boltzmann weights from energy values.

        Args:
            values: Array of energy values in Hartree.

        Returns:
            Array of Boltzmann weights (summing to 1 for valid entries).

        """
        vals = np.array(values, dtype=float)
        valid = ~np.isnan(vals)
        n = int(np.sum(valid))
        if n == 0:
            return np.full_like(vals, float("nan"))
        if n == 1:
            w = np.zeros_like(vals)
            w[valid] = 1.0
            return w
        kcal = vals * EH_TO_KCAL
        vmin = np.min(kcal[valid])
        kT = R_KCAL * self.temperature
        exp = np.clip(-(kcal - vmin) / kT, -700, 700)
        weights: NDArray[np.float64] = np.exp(exp)
        weights[~valid] = 0.0
        total = np.sum(weights)
        if total > 0:
            weights /= total
        return weights

    @staticmethod
    def wavg(values: NDArray[np.float64], weights: NDArray[np.float64]) -> float:
        """Compute a weighted average.

        Args:
            values: Array of values.
            weights: Array of weights.

        Returns:
            Weighted average, or NaN if no valid values.

        """
        vals = np.array(values, dtype=float)
        valid = ~np.isnan(vals)
        if not np.any(valid):
            return float("nan")
        s = np.sum(weights[valid])
        return float(np.sum(vals[valid] * weights[valid]) / s) if s > 0 else float("nan")

    @staticmethod
    def minimum(values: NDArray[np.float64]) -> float:
        """Compute the minimum of an array, ignoring NaNs.

        Args:
            values: Array of values.

        Returns:
            Minimum value, or NaN if no valid entries.

        """
        vals = np.array(values, dtype=float)
        valid = ~np.isnan(vals)
        return float(np.min(vals[valid])) if np.any(valid) else float("nan")

    def _compute_folder_stats(self, confs: list[dict[str, Any]], step: int | None = None) -> FolderStats:
        """Compute per-property statistics for a list of conformers.

        Args:
            confs: List of conformer records.
            step: Protocol step index.

        Returns:
            Dictionary with ``nconf`` and per-property stats
            (``values``, ``rel``, ``min``, ``weights``, ``wavg_abs``, ``wavg_rel``).

        """
        props = {p: self.get_properties(confs, p, step=step) for p in self.PROPERTIES}

        stats: FolderStats = {}
        for p in self.PROPERTIES:
            vals = props[p]
            min_p = self.minimum(vals)
            rel = np.full_like(vals, float("nan"))
            if not np.isnan(min_p):
                valid = ~np.isnan(vals)
                rel[valid] = (vals[valid] - min_p) * EH_TO_KCAL
            w_p = self.compute_weights(vals)
            stats[p] = {
                "values": vals,
                "rel": rel,
                "min": min_p,
                "weights": w_p,
                "wavg_abs": self.wavg(vals, w_p),
                "wavg_rel": self.wavg(rel, w_p),
            }

        stats["nconf"] = len(confs)
        return stats

    def _recompute_thermochemistry(self, confs: list[dict[str, Any]], label: str, step: int | None) -> None:
        """Recompute thermochemistry for all conformers in a list.

        Args:
            confs: List of conformer records.
            label: Human-readable label for logging.
            step: Protocol step index. If ``None``, uses the last step.

        """
        if not confs:
            return
        n_ok = 0
        n_skip = 0
        for conf in confs:
            if step is None:
                step_key = max(conf["energies"].keys(), key=int) if isinstance(conf.get("energies"), dict) else None
            else:
                step_key = str(step)
            if step_key is None or step_key not in conf.get("energies", {}):
                n_skip += 1
                continue
            rec = conf["energies"][step_key]
            if recompute_energy_record(
                rec, conf,
                temperature=self.temperature,
                pressure=self.pressure,
                cut_off=self.cut_off,
                alpha=self.alpha,
                linear=self.linear,
                mult=self.mult,
            ):
                n_ok += 1
            else:
                n_skip += 1
        if n_ok > 0:
            print(f"  [RRHO] {label}: recomputed thermochemistry for {n_ok} conformers"
                  f"{f' ({n_skip} skipped)' if n_skip else ''}")

    def load_all_data(self) -> None:
        """Load all GS and TS checkpoint data and compute folder statistics."""
        for name, path in self.gs_dirs.items():
            confs = self.load_checkpoint(path)
            self.gs_data[name] = confs
            if self.rrho:
                self._recompute_thermochemistry(confs, f"GS/{name}", self.gs_step)
            self.gs_stats[name] = self._compute_folder_stats(confs, step=self.gs_step) if confs else None
        for name, path in self.ts_dirs.items():
            confs = self.load_checkpoint(path)
            self.ts_data[name] = confs
            if self.rrho:
                self._recompute_thermochemistry(confs, f"TS/{name}", self.ts_step)
            self.ts_stats[name] = self._compute_folder_stats(confs, step=self.ts_step) if confs else None

    def _display_name(self, name: str, label: str) -> str:
        """Generate a short display name for a directory.

        Args:
            name: Directory key.
            label: ``"GS"`` or ``"TS"``.

        Returns:
            Formatted display name, e.g. ``"GS_01"``.

        """
        names = sorted(self.gs_dirs.keys()) if label == "GS" else sorted(self.ts_dirs.keys())
        return f"{label}_{names.index(name):02d}"

    def _conf_table(self, directories: dict[str, str], data: dict[str, list[dict[str, Any]]],
                    stats_dict: dict[str, FolderStats | None], label: str,
                    step: int | None, lines: list[str]) -> None:
        """Append a formatted conformer table for a set of directories.

        Args:
            directories: Mapping of directory names to paths.
            data: Mapping of directory names to conformer lists.
            stats_dict: Mapping of directory names to stats dictionaries.
            label: ``"GS"`` or ``"TS"``.
            step: Protocol step index.
            lines: List of output lines to append to.

        """
        for name in sorted(directories.keys()):
            confs = data.get(name, [])
            st = stats_dict.get(name)
            if not confs or st is None:
                continue
            dname = self._display_name(name, label)
            lines.append(f"{label}: {dname}  \u2014  {st['nconf']} conformers")
            lines.append("-" * 170)
            rows: list[list[object]] = []
            for idx, c in enumerate(confs):
                E = self.extract_property(c, "E", step=step)
                Ez = self.extract_property(c, "E+ZPVE", step=step)
                H = self.extract_property(c, "H", step=step)
                G = self.extract_property(c, "G", step=step)
                Erel = st["E"]["rel"][idx]
                Ezrel = st["E+ZPVE"]["rel"][idx]
                Hrel = st["H"]["rel"][idx]
                Grel = st["G"]["rel"][idx]
                rows.append([
                    c["number"],
                    f"{E:{FMT_EH}}" if not np.isnan(E) else "N/A",
                    f"{Erel:{FMT_REL}}" if not np.isnan(Erel) else "N/A",
                    f"{Ez:{FMT_EH}}" if not np.isnan(Ez) else "N/A",
                    f"{Ezrel:{FMT_REL}}" if not np.isnan(Ezrel) else "N/A",
                    f"{H:{FMT_EH}}" if not np.isnan(H) else "N/A",
                    f"{Hrel:{FMT_REL}}" if not np.isnan(Hrel) else "N/A",
                    f"{G:{FMT_EH}}" if not np.isnan(G) else "N/A",
                    f"{Grel:{FMT_REL}}" if not np.isnan(Grel) else "N/A",
                ])
            if rows:
                lines.append(tabulate(rows, headers=[
                    "Conf#", "E (Eh)", "Erel (kcal/mol)",
                    "E+ZPVE (Eh)", "E+ZPVErel (kcal/mol)",
                    "H_total (Eh)", "Hrel (kcal/mol)",
                    "G (Eh)", "Grel (kcal/mol)",
                ], tablefmt="simple", disable_numparse=True))
            else:
                lines.append("    (no data)")
            lines.append("")

    def generate_all_conformer_tables(self) -> str:
        """Generate conformer tables for all GS and TS ensembles.

        Returns:
            Formatted string of all conformer tables.

        """
        lines: list[str] = []
        lines.append("=" * 170)
        lines.append("  CONFORMER TABLES: ALL GS AND TS ENSEMBLES")
        lines.append("=" * 170)
        lines.append("")
        self._conf_table(self.gs_dirs, self.gs_data, self.gs_stats, "GS", self.gs_step, lines)
        self._conf_table(self.ts_dirs, self.ts_data, self.ts_stats, "TS", self.ts_step, lines)
        return "\n".join(lines)

    def generate_summary_table(self) -> str:
        """Generate a summary table of Boltzmann-weighted averages and minima.

        Returns:
            Formatted summary table string.

        """
        lines: list[str] = []
        lines.append("=" * 170)
        lines.append("  SUMMARY: BOLTZMANN-WEIGHTED AVERAGES AND MINIMA (Eh)")
        lines.append("=" * 170)
        lines.append("")

        for label, dirs, stats_dict in [("GS", self.gs_dirs, self.gs_stats), ("TS", self.ts_dirs, self.ts_stats)]:
            lines.append(f"  {label}")
            lines.append("-" * 170)
            header = ["Ensemble", "nConf", "E_av", "E+ZPVE_av", "H_av", "G_av",
                       "E_min", "E+ZPVE_min", "H_min", "G_min"]
            rows: list[list[object]] = []
            for name in sorted(dirs.keys()):
                st = stats_dict.get(name)
                if st is None or st["nconf"] == 0:
                    continue
                row: list[object] = [self._display_name(name, label), st["nconf"]]
                for p in self.PROPERTIES:
                    v = st[p]["wavg_abs"]
                    row.append(f"{v:{FMT_EH}}" if not np.isnan(v) else "N/A")
                for p in self.PROPERTIES:
                    v = st[p]["min"]
                    row.append(f"{v:{FMT_EH}}" if not np.isnan(v) else "N/A")
                rows.append(row)
            if rows:
                lines.append(tabulate(rows, headers=header, tablefmt="simple", disable_numparse=True))
            lines.append("")

        return "\n".join(lines)

    def generate_double_entry_tables(self) -> str:
        """Generate double-entry TS minus GS tables for each property and statistic mode.

        Includes a minimum-barrier summary across all GS/TS pairs.

        Returns:
            Formatted double-entry table string.

        """
        lines: list[str] = []
        lines.append("=" * 130)
        lines.append("  DOUBLE-ENTRY TABLES: TS - GS  (kcal/mol)")
        lines.append("=" * 130)
        lines.append("")

        gs_names = sorted(self.gs_dirs.keys())
        ts_names = sorted(self.ts_dirs.keys())
        if not gs_names or not ts_names:
            lines.append("  (need at least one GS and one TS directory)")
            return "\n".join(lines)

        for mode, mode_label in [("wavg_abs", "Averaged (Boltzmann-weighted)"), ("min", "Minimum")]:
            for p in self.PROPERTIES:
                title = f"{p} \u2014 {mode_label}"
                lines.append(f"  {title}")
                lines.append("  " + "-" * (len(title) + 2))
                lines.append("    Rows: GS  |  Columns: TS  |  Value = TS \u2212 GS (kcal/mol)")
                lines.append("")
                rows: list[list[str]] = []
                for gs in gs_names:
                    g_st = self.gs_stats.get(gs)
                    if g_st is None or g_st["nconf"] == 0:
                        continue
                    g_val = g_st[p][mode]
                    row = [self._display_name(gs, "GS")]
                    for ts in ts_names:
                        t_st = self.ts_stats.get(ts)
                        if t_st is None or t_st["nconf"] == 0:
                            row.append("N/A")
                            continue
                        t_val = t_st[p][mode]
                        if np.isnan(g_val) or np.isnan(t_val):
                            row.append("N/A")
                        else:
                            row.append(f"{(t_val - g_val) * EH_TO_KCAL:.2f}")
                    rows.append(row)
                if rows:
                    ts_headers = [self._display_name(t, "TS") for t in ts_names]
                    lines.append(tabulate(rows, headers=["GS \\ TS"] + ts_headers, tablefmt="simple", disable_numparse=True))
                    lines.append("")

        lines.append("")
        lines.append("  MIN BARRIER ACROSS ALL GS/TS PAIRS (kcal/mol)")
        lines.append("  " + "-" * 60)
        lines.append("")

        min_barrier: list[float] = []
        avg_barrier: list[float] = []
        for p in self.PROPERTIES:
            min_diffs: list[float] = []
            avg_diffs: list[float] = []
            for gs in gs_names:
                g_st = self.gs_stats.get(gs)
                if g_st is None or g_st["nconf"] == 0:
                    continue
                g_min = g_st[p]["min"]
                g_avg = g_st[p]["wavg_abs"]
                if np.isnan(g_min) or np.isnan(g_avg):
                    continue
                for ts in ts_names:
                    t_st = self.ts_stats.get(ts)
                    if t_st is None or t_st["nconf"] == 0:
                        continue
                    t_min = t_st[p]["min"]
                    t_avg = t_st[p]["wavg_abs"]
                    if np.isnan(t_min) or np.isnan(t_avg):
                        continue
                    min_diffs.append((t_min - g_min) * EH_TO_KCAL)
                    avg_diffs.append((t_avg - g_avg) * EH_TO_KCAL)
            min_barrier.append(min(min_diffs) if min_diffs else float("nan"))
            avg_barrier.append(min(avg_diffs) if avg_diffs else float("nan"))

        header = [""] + self.PROPERTIES
        rows = [
            ["Min barrier (min)"] + [f"{v:.2f}" if not np.isnan(v) else "N/A" for v in min_barrier],
            ["Min barrier (avg)"] + [f"{v:.2f}" if not np.isnan(v) else "N/A" for v in avg_barrier],
        ]
        lines.append(tabulate(rows, headers=header, tablefmt="simple", disable_numparse=True))
        lines.append("")

        return "\n".join(lines)

    def generate_report(self) -> str:
        """Generate the full report combining all tables.

        Returns:
            Complete report string.

        """
        return "\n\n".join([
            self.generate_all_conformer_tables(),
            self.generate_summary_table(),
            self.generate_double_entry_tables(),
        ])

    def save_report(self, path: str) -> None:
        """Write the report to a file.

        Args:
            path: Output file path.

        """
        with open(path, "w") as f:
            f.write(self.generate_report())

    @classmethod
    def run_from_workdir(cls, workdir: str, temperature: float = DEFAULT_TEMP,
                         save: bool = True, gs_step: int | None = None, ts_step: int | None = None,
                         logger: OrchestratorLogger | None = None,
                         **rrho_kwargs: Unpack[RRHOKwargs]) -> str:
        """Generate a report for a working directory and optionally save it.

        Args:
            workdir: Path to the rot8 working directory.
            temperature: Temperature in K.
            save: Whether to save the report to ``report_GS_TS.txt``.
            gs_step: GS protocol step index.
            ts_step: TS protocol step index.
            logger: Optional logger instance.
            **rrho_kwargs: Additional keyword arguments passed to the constructor
                (e.g. ``rrho``, ``pressure``, ``cut_off``, ``alpha``, ``linear``, ``mult``).

        Returns:
            Report string (empty if no checkpoint data found).

        """
        gen = cls(workdir, temperature, gs_step=gs_step, ts_step=ts_step, **rrho_kwargs)
        gen.scan_directories()
        if not gen.gs_dirs and not gen.ts_dirs:
            if logger:
                logger.warn("No checkpoint.json found \u2014 skipping report generation")
            return ""
        gen.auto_map_step()
        gen.load_all_data()
        report = gen.generate_report()
        if save and report.strip():
            path = os.path.join(workdir, "report_GS_TS.txt")
            gen.save_report(path)
            if logger:
                logger.info(f"Report saved to {os.path.basename(path)}  ({len(gen.gs_dirs)} GS / {len(gen.ts_dirs)} TS)")
        return report

