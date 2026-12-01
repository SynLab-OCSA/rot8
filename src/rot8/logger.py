"""Logger of the rot8 orchestrator with timers and workflow-specific messages."""

import logging
import time
import sys
from typing import TypedDict, Unpack
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import timedelta
from tabulate import tabulate

from rotobond.logger.formatter import ColoredFormatter
from rotobond.utils.constants import DEBUG
from rot8.title import title

DEFAULT_LEVEL: int = logging.DEBUG if DEBUG else logging.INFO


class _SeparatorKwargs(TypedDict, total=False):
    """Optional keyword arguments of :meth:`OrchestratorLogger._separator`."""

    char: str
    width: int


class OrchestratorLogger(logging.Logger):
    """Custom logger for the rot8 orchestrator.

    Extends :class:`logging.Logger` with formatted output, named timers,
    and semantic event methods for each phase of the rotational barrier
    search workflow.

    Attributes:
        ARROW: Unicode arrow character (→).
        TICK: Unicode checkmark character (✓).
        FAIL: Unicode cross mark character (✗).
        WARN: Unicode warning character (⚠).
        SPLIT: Vertical bar separator.
        KCAL: Unit string for kcal/mol.
    """

    ARROW = "→"
    TICK = "✓"
    FAIL = "✗"
    WARN = "⚠"
    SPLIT = "|"
    KCAL = "kcal/mol"

    def __init__(self, name: str = "Orchestrator", level: int = DEFAULT_LEVEL) -> None:
        """Initialize the orchestrator logger.

        Args:
            name: Logger name.
            level: Logging level. Defaults to DEBUG or INFO based on the
                environment DEBUG variable.

        """
        super().__init__(name, level=level)
        self._timers: dict[str, float] = {}

    def title_screen(self) -> None:
        """Print the application title banner."""
        self.info(title)

    # Formatters

    def _separator(self, title: str = "", char: str = "=", width: int = 70) -> None:
        """Print a separator line with an optional centered title.

        Args:
            title: Optional title to center within the separator.
            char: Character used for the separator line.
            width: Total width of the separator line in characters.

        """
        if title:
            self.info(f"\n{char * width}")
            self.info(f"{title:^{width}}")
            self.info(f"{char * width}")
        else:
            self.info(f"{char * width}")

    def table(
        self,
        title: str,
        data: Sequence[Sequence[object]],
        headers: list[str],
        **kwargs: Unpack[_SeparatorKwargs],
    ) -> None:
        """Print a formatted ASCII table.

        Args:
            title: Table title, printed as a separator header.
            data: List of rows, where each row is a list of values.
            headers: Column header names.
            **kwargs: Separator options (``char``, ``width``) forwarded to
                :meth:`_separator`.

        """
        self._separator(title, **kwargs)
        self.info("\n" + tabulate(data, headers=headers, floatfmt=".10f", disable_numparse=True))

    # Timers

    def _start_timer(self, key: str) -> None:
        """Start a named timer.

        Args:
            key: Timer identifier.

        """
        self._timers[key] = time.perf_counter()

    def _stop_timer(self, key: str) -> float:
        """Stop a named timer and return the elapsed time.

        Args:
            key: Timer identifier.

        Returns:
            Elapsed time in seconds, or 0.0 if the timer was not found.

        """
        if key not in self._timers:
            return 0.0
        elapsed = time.perf_counter() - self._timers[key]
        del self._timers[key]
        return elapsed

    @contextmanager
    def track_phase(self, name: str, **context: object) -> Iterator[None]:
        """Track the duration of a named phase as a context manager.

        Logs completion with timing on success, or an error message on
        exception.

        Args:
            name: Phase name for logging.
            **context: Additional context key-value pairs (currently unused).

        Yields:
            Nothing; control is handed to the body of the ``with`` block.

        Raises:
            Exception: Any exception raised inside the block is logged and
                re-raised.

        """
        self._start_timer(name)
        try:
            yield
        except Exception as e:
            elapsed = self._stop_timer(name)
            self.fail(f"{name} failed after {elapsed:.2f}s: {e}")
            raise
        else:
            elapsed = self._stop_timer(name)
            self.info(f"  {self.TICK} {name} completed in {elapsed:.2f}s")

    # Semantic: lifecycle

    def startup(
        self,
        ensemble: str,
        protocol: str,
        dihedral: list[int],
        angle_step: float,
        freeze: bool,
    ) -> None:
        """Log the start of the orchestrator workflow.

        Args:
            ensemble: Path to the initial ensemble file.
            protocol: Path to the protocol file.
            dihedral: Four atom indices defining the rotating dihedral.
            angle_step: Rotation angle step in degrees.
            freeze: Whether the frozen dihedral pre-optimization is enabled.

        """
        self.title_screen()
        self._separator("ORCHESTRATOR WORKFLOW", char="=")
        self.info(f"Ensemble:     {ensemble}")
        self.info(f"Protocol:     {protocol}")
        self.info(f"Dihedral:     {dihedral}")
        self.info(f"Angle step:   {angle_step}°")
        self.info(f"Freeze:       {freeze}")
        self.info("")
        self._start_timer("workflow")

    def shutdown(self, barrier_Eh: float | None = None, barrier_kcal: float | None = None) -> None:
        """Log the successful completion of the workflow.

        Prints the total elapsed time and optionally the rotational barrier.

        Args:
            barrier_Eh: Rotational barrier in Hartree.
            barrier_kcal: Rotational barrier in kcal/mol.

        """
        elapsed = self._stop_timer("workflow")
        self._separator("WORKFLOW COMPLETED SUCCESSFULLY", char="*")
        if barrier_Eh is not None:
            self.info(f"{self.ARROW} Barrier: {barrier_Eh:.4f} Eh  ({barrier_kcal:.2f} {self.KCAL})")
        self.info(f"{self.TICK} Total elapsed time: {timedelta(seconds=elapsed)}")
        self.info("")

    # Semantic: phases

    def init_opt(self, dirname: str) -> None:
        """Log the start of the initial optimization phase.

        Args:
            dirname: Directory name for the initial ensemble optimization.

        """
        self.info("")
        self._separator("PHASE 1: INITIAL OPTIMIZATION", width=60, char="-")
        self.info(f"{self.ARROW} Running ensemble optimization in '{dirname}'")
        self._start_timer("init_opt")

    def init_opt_done(self) -> None:
        """Log the completion of the initial optimization phase."""
        elapsed = self._stop_timer("init_opt")
        self.info(f"  {self.TICK} Initial optimization done in {elapsed:.2f}s")

    def angle_start(self, angle: float) -> None:
        """Log the start of a rotation loop iteration.

        Args:
            angle: Current rotation angle in degrees.

        """
        self.info("")
        self._separator(f"ROTATION LOOP: {angle}°", width=70, char="=")

    def rot8_step(self, step_prefix: str) -> None:
        """Log the start of a rot8 NEB calculation.

        Args:
            step_prefix: Step directory prefix (e.g. ``"step_001_ang_30"``).

        """
        self.info(f"{self.ARROW} [RotoBOND] Generating TS and Products {self.SPLIT} {step_prefix}")
        self._start_timer("rot8")

    def rot8_done(self) -> None:
        """Log the completion of a rot8 NEB calculation."""
        elapsed = self._stop_timer("rot8")
        self.info(f"    {self.TICK} RotoBOND done in {elapsed:.2f}s")

    def enan_frozen_opt(self, step_prefix: str, fix_type: str = "dihedral") -> None:
        """Log the start of a frozen ensemble optimization.

        Args:
            step_prefix: Step directory prefix.
            fix_type: ``"dihedral"`` or ``"atom"``.

        """
        label = "Frozen dihedral" if fix_type == "dihedral" else "Frozen atoms"
        self.info(f"{self.ARROW} [EnAn] {label} optimization {self.SPLIT} {step_prefix}")
        self._start_timer("frozen")

    def enan_frozen_done(self) -> None:
        """Log the completion of a frozen-dihedral optimization."""
        elapsed = self._stop_timer("frozen")
        self.info(f"    {self.TICK} Frozen optimization done in {elapsed:.2f}s")

    def enan_ts_opt(self, step_prefix: str) -> None:
        """Log the start of a TS optimization.

        Args:
            step_prefix: Step directory prefix.

        """
        self.info(f"{self.ARROW} [EnAn] TS optimization {self.SPLIT} {step_prefix}")
        self._start_timer("ts")

    def enan_ts_done(self) -> None:
        """Log the completion of a TS optimization."""
        elapsed = self._stop_timer("ts")
        self.info(f"    {self.TICK} TS optimization done in {elapsed:.2f}s")

    def enan_prod_opt(self, step_prefix: str) -> None:
        """Log the start of a product optimization.

        Args:
            step_prefix: Step directory prefix.

        """
        self.info(f"{self.ARROW} [EnAn] Product optimization {self.SPLIT} {step_prefix}")
        self._start_timer("prod")

    def enan_prod_done(self) -> None:
        """Log the completion of a product optimization."""
        elapsed = self._stop_timer("prod")
        self.info(f"    {self.TICK} Product optimization done in {elapsed:.2f}s")

    def pca_run(self) -> None:
        """Log the start of the final PCA clustering phase."""
        self.info("")
        self._separator("PHASE 5: FINAL PCA", width=60, char="-")
        self.info(f"{self.ARROW} Gathering all structures and running clustering...")
        self._start_timer("pca")

    def pca_done(self) -> None:
        """Log the completion of the final PCA clustering phase."""
        elapsed = self._stop_timer("pca")
        self.info(f"  {self.TICK} PCA done in {elapsed:.2f}s")

    def success(self, barrier_Eh: float | None = None, barrier_kcal: float | None = None) -> None:
        """Log the overall workflow success.

        Delegates to :meth:`shutdown`.

        Args:
            barrier_Eh: Rotational barrier in Hartree.
            barrier_kcal: Rotational barrier in kcal/mol.

        """
        self.shutdown(barrier_Eh, barrier_kcal)

    # Semantic: messages

    def success_msg(self, message: str) -> None:
        """Log a success message prefixed with a checkmark.

        Args:
            message: The success message text.

        """
        self.info(f"{self.TICK} {message}")

    def fail(self, message: str) -> None:
        """Log an error message prefixed with a cross-mark.

        Args:
            message: The error message text.

        """
        self.error(f"{self.FAIL} {message}")

    def warn(self, message: str) -> None:  # type: ignore[override]
        """Log a warning message prefixed with a warning symbol.

        Args:
            message: The warning message text.

        """
        self.warning(f"{self.WARN} {message}")

    def calc_init(self, engine: str, method: str, solvent: str | None = None) -> None:
        """Log calculator initialization details.

        Args:
            engine: Calculator engine name (e.g. ``"aimnet"``).
            method: Engine-specific method (e.g. ``"aimnet2_wb97m_d3_0.pt"``).
            solvent: Optional solvent name for ALPB solvation.

        """
        solv_str = f" | Solvent ALPB({solvent})" if solvent else " | Gas Phase"
        self.info(f"Initializing {engine} (Method: {method}{solv_str})")

    def calc_conversion_fail(self, error_msg: str) -> None:
        """Log a warning about a failed SinglePointCalculator conversion.

        Args:
            error_msg: The error message from the conversion attempt.

        """
        self.warning(f"Could not convert to SinglePointCalculator: {error_msg}")

    def dihedral_check(
        self,
        hybrid: str,
        tolerance: float,
        dihedrals: list[float],
        diffs: list[float],
        n_clusters: int,
        clusters: list[list[float]],
        n_kept: int,
        n_removed: int,
    ) -> None:
        """Log the results of a dihedral consistency check.

        Args:
            hybrid: Hybridization type string (e.g. ``"sp3-sp3"``).
            tolerance: Dihedral tolerance in degrees.
            dihedrals: Computed dihedral angles for all conformers.
            diffs: Signed differences from the reference dihedral.
            n_clusters: Number of dihedral clusters detected.
            clusters: Dihedral values grouped by cluster.
            n_kept: Number of conformers kept within tolerance.
            n_removed: Number of conformers removed outside tolerance.

        """
        self._separator("DIHEDRAL CONSISTENCY CHECK", char="=")

        self.info(f"{self.ARROW} Bond type: {hybrid}  (tolerance: {tolerance:.0f}°)")
        if n_clusters > 1:
            for i, cluster in enumerate(clusters):
                n = len(cluster)
                c_mean = sum(cluster) / n
                c_min = min(cluster)
                c_max = max(cluster)
                self.info(f"  Cluster {i+1}: n={n}  mean={c_mean:.1f}°  range=[{c_min:.1f}°, {c_max:.1f}°]")
            self.info(f"{self.ARROW} Keeping cluster containing the first conformer")
        if n_removed > 0:
            self.info(f"{self.ARROW} Dihedrals: {[f'{d:.1f}°' for d in dihedrals]}")
            self.info(f"{self.ARROW} {n_removed} conformer{'s' if n_removed > 1 else ''} outside "
                      f"±{tolerance:.0f}° — removed")
        kept_dih = [d for i, d in enumerate(dihedrals) if abs(diffs[i]) <= tolerance]
        self.info(f"  {self.TICK} {n_kept} conformer{'s' if n_kept > 1 else ''} within tolerance: "
                      f"{[f'{d:.1f}°' for d in kept_dih]}")

    def critical_error(self, error_type: str, message: str) -> None:
        """Log a critical error with a prominent banner.

        Args:
            error_type: Category or type of the error.
            message: Detailed error message.

        """
        self._separator("CRITICAL ERROR", char="!")
        self.critical(f"Type:    {error_type}")
        self.critical(f"Message: {message}")
        self._separator(char="!", width=70)


def create_logger(
    output_file: str | None = None,
    debug: bool = False,
    disable_color: bool = False,
) -> OrchestratorLogger:
    """Create and configure an OrchestratorLogger instance.

    Args:
        output_file: Optional path to a log file. If None, logs to stdout.
        debug: Enable DEBUG-level logging.
        disable_color: Disable ANSI color codes in output.

    Returns:
        Configured OrchestratorLogger instance.

    """
    logger = OrchestratorLogger("Orchestrator", level=logging.DEBUG if debug else logging.INFO)

    if logger.handlers:
        logger.handlers.clear()

    logger.propagate = False

    use_colors = not disable_color

    if output_file:
        try:
            fh = logging.FileHandler(output_file, mode="a")
            fh.setFormatter(ColoredFormatter("%(message)s", use_colors=use_colors))
            logger.addHandler(fh)
        except Exception as e:
            sys.stderr.write(f"[ERROR] Could not create file handler for {output_file}: {e}\n")

    return logger
