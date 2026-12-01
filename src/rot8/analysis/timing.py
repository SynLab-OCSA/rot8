"""Parse rot8 log files and produce a timing breakdown.

CLI usage::

    rot8_timing [workdir] [--json] [--detailed]
"""

import re
import sys
import json
import argparse
from pathlib import Path
from dataclasses import dataclass, field, asdict


_ANSI_RE = re.compile(r'\x1b\[[0-9;]*[a-zA-Z]')

RE_INIT_OPT   = re.compile(r'✓ Initial optimization done in ([\d.]+)s')
RE_ROTOBOND   = re.compile(r'✓ RotoBOND done in ([\d.]+)s')
RE_FROZEN     = re.compile(r'✓ Frozen optimization done in ([\d.]+)s')
RE_TS         = re.compile(r'✓ TS optimization done in ([\d.]+)s')
RE_PROD       = re.compile(r'✓ Product optimization done in ([\d.]+)s')
RE_PCA        = re.compile(r'✓ PCA done in ([\d.]+)s')
RE_TOTAL      = re.compile(r'✓ Total elapsed time: ([\d:.]+)')
RE_STEP_LABEL = re.compile(r'→ \[RotoBOND\].*?\|\s*(\S+)')

RE_TOPOLOGY   = re.compile(r'✓ Completed TOPOLOGY ANALYSIS in ([\d.]+)s')
RE_REACT_OPT  = re.compile(r'✓ Completed REACTANT OPTIMIZATION in ([\d.]+)s')
RE_NEB        = re.compile(r'✓ Completed NEB OPTIMIZATION \(.*?\) in ([\d.]+)s')
RE_RB_TOTAL   = re.compile(r'✓ Elapsed Time: (.+)')


def _parse_timedelta(s: str) -> float:
    """Convert a ``H:MM:SS(.ffffff)`` or ``MM:SS`` string to seconds.

    Args:
        s: Time string as printed by :class:`datetime.timedelta`.

    Returns:
        Duration in seconds, or 0.0 if the format is not recognised.

    """
    parts = s.strip().split(':')
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    elif len(parts) == 2:
        return int(parts[0]) * 60 + float(parts[1])
    return 0.0


def _strip_ansi(text: str) -> str:
    """Remove ANSI escape sequences (colors) from a text.

    Args:
        text: Text possibly containing ANSI escape codes.

    Returns:
        Text without escape codes.

    """
    return _ANSI_RE.sub('', text)


@dataclass
class StepTiming:
    """Wall-clock timings of one rotation step, in seconds.

    Attributes:
        step_name: Step label (e.g. ``"step_001_ang_120"``).
        rotobond: Time spent in the rotobond path search.
        enan_frozen: Time spent in the frozen pre-optimization.
        enan_ts: Time spent in the TS optimization (frozen time included).
        enan_prod: Time spent in the product optimization.

    """

    step_name: str = ''
    rotobond: float = 0.0
    enan_frozen: float = 0.0
    enan_ts: float = 0.0
    enan_prod: float = 0.0


@dataclass
class RotoBondSubTiming:
    """Sub-step timings of a single rotobond run, in seconds.

    Attributes:
        topology: Topology analysis time.
        reactant_opt: Reactant optimization time.
        neb: Path (NEB) optimization time.
        total: Total elapsed time.

    """

    topology: float = 0.0
    reactant_opt: float = 0.0
    neb: float = 0.0
    total: float = 0.0


@dataclass
class TimingData:
    """Timing breakdown of a complete rot8 run, in seconds.

    Attributes:
        init_opt: Initial GS optimization time.
        steps: Per-step timings (the initial optimization is ``step_000``).
        pca: Final PCA clustering time.
        total_elapsed: Total elapsed time of the workflow.
        has_freeze: Whether frozen pre-optimizations were run.
        rotobond_subtiming: Rotobond sub-step timings per conformer, keyed by
            rotation step directory.

    """

    init_opt: float = 0.0
    steps: list[StepTiming] = field(default_factory=list)
    pca: float = 0.0
    total_elapsed: float = 0.0
    has_freeze: bool = True
    rotobond_subtiming: dict[str, list[RotoBondSubTiming]] = field(default_factory=dict)

    @property
    def total_rotobond(self) -> float:
        """Total time spent in rotobond across all steps."""
        return sum(s.rotobond for s in self.steps)

    @property
    def total_enan_phases(self) -> float:
        """Total time spent in ensemble-analyzer phases, PCA included."""
        return sum(
            s.enan_frozen + s.enan_ts + s.enan_prod for s in self.steps
        ) + self.pca

    @property
    def accounted(self) -> float:
        """Time accounted for by rotobond and ensemble-analyzer phases."""
        return self.total_rotobond + self.total_enan_phases

    @property
    def overhead(self) -> float:
        """Elapsed time not accounted for by any tracked phase (never negative)."""
        return max(0.0, self.total_elapsed - self.accounted)


def parse_rot8_out(path: str) -> TimingData:
    """Parse the timings printed in a rot8 log file.

    Args:
        path: Path to the rot8 log (``rot8.out``).

    Returns:
        Timing breakdown of the run.

    """
    text = _strip_ansi(Path(path).read_text())
    data = TimingData()

    if m := RE_INIT_OPT.search(text):
        data.init_opt = float(m.group(1))
        st0 = StepTiming(step_name='step_000', enan_ts=data.init_opt)
        data.steps.append(st0)

    step_labels = RE_STEP_LABEL.findall(text)
    rb_times = [float(x) for x in RE_ROTOBOND.findall(text)]
    fr_times = [float(x) for x in RE_FROZEN.findall(text)]
    ts_times = [float(x) for x in RE_TS.findall(text)]
    pr_times = [float(x) for x in RE_PROD.findall(text)]

    data.has_freeze = len(fr_times) > 0

    n_steps = max(len(rb_times), len(pr_times))
    for i in range(n_steps):
        st = StepTiming()
        st.step_name = step_labels[i] if i < len(step_labels) else f'step_{i+1:03d}'
        if i < len(rb_times):
            st.rotobond = rb_times[i]
        if i < len(fr_times):
            st.enan_ts += fr_times[i]
        if i < len(ts_times):
            st.enan_ts += ts_times[i]
        if i < len(pr_times):
            st.enan_prod = pr_times[i]
        data.steps.append(st)

    if m := RE_PCA.search(text):
        data.pca = float(m.group(1))

    if m := RE_TOTAL.search(text):
        data.total_elapsed = _parse_timedelta(m.group(1))

    return data


def parse_rotobond_log(path: str) -> RotoBondSubTiming | None:
    """Parse the sub-step timings printed in a rotobond log file.

    Args:
        path: Path to a ``rotobond_*.out`` log.

    Returns:
        Sub-step timings, or None if the file is unreadable or has no timings.

    """
    try:
        text = _strip_ansi(Path(path).read_text())
    except (OSError, FileNotFoundError):
        return None

    rt = RotoBondSubTiming()
    if m := RE_TOPOLOGY.search(text):
        rt.topology = float(m.group(1))
    if m := RE_REACT_OPT.search(text):
        rt.reactant_opt = float(m.group(1))
    if m := RE_NEB.search(text):
        rt.neb = float(m.group(1))
    if m := RE_RB_TOTAL.search(text):
        rt.total = _parse_timedelta(m.group(1))

    if rt.total == 0 and (rt.topology or rt.reactant_opt or rt.neb):
        rt.total = rt.topology + rt.reactant_opt + rt.neb

    return rt if (rt.total > 0 or rt.topology > 0) else None


def scan_rotobond_subtiming(workdir: str) -> dict[str, list[RotoBondSubTiming]]:
    """Collect rotobond sub-step timings from every rotation step directory.

    Args:
        workdir: Path to the rot8 working directory.

    Returns:
        Mapping of ``step_*_rot`` directory names to the per-conformer timings.

    """
    results = {}
    step_dirs = sorted(Path(workdir).glob('step_*_rot'))
    for sd in step_dirs:
        step_key = sd.name
        conf_timings = []
        for cd in sorted(sd.glob('conf_*')):
            for log_file in cd.glob('rotobond_*.out'):
                if rt := parse_rotobond_log(str(log_file)):
                    conf_timings.append(rt)
        if conf_timings:
            results[step_key] = conf_timings
    return results


def _fmt(s: float) -> str:
    """Format a duration in seconds with one decimal.

    Args:
        s: Duration in seconds.

    Returns:
        Formatted duration.

    """
    return f'{s:.1f}'

def _pct(v: float, total: float) -> str:
    """Format a value as a percentage of a total.

    Args:
        v: Partial value.
        total: Reference total.

    Returns:
        Percentage with one decimal, or ``"-"`` if ``total`` is not positive.

    """
    if total <= 0:
        return '-'
    return f'{v / total * 100:.1f}%'


def format_table(data: TimingData) -> str:
    """Format the per-step timing table and the overall breakdown.

    Args:
        data: Parsed timing data.

    Returns:
        Formatted multi-line table.

    """
    lines = []
    sep = '─' * 68

    lines.append(f'  {"TIMING BREAKDOWN":^66s}')
    lines.append(f'  {sep}')

    hdr = f'  {"Step":22s} {"RotoBOND":>10s}  {"EnAn TS":>8s}  {"EnAn Prod":>10s}  {"Step tot":>9s}'
    lines.append(f'  {sep}')
    lines.append(hdr)
    lines.append(f'  {"━"*68}')

    for s in data.steps:
        st = s.rotobond + s.enan_ts + s.enan_prod
        lines.append(
            f'  {s.step_name:22s}'
            f'  {_fmt(s.rotobond):>8s}'
            f'  {_fmt(s.enan_ts):>8s}'
            f'  {_fmt(s.enan_prod):>10s}'
            f'  {_fmt(st):>9s}'
        )

    lines.append(f'  {"━"*68}')
    lines.append(
        f'  {"Total":22s}'
        f'  {_fmt(data.total_rotobond):>8s}'
        f'  {_fmt(sum(s.enan_ts for s in data.steps)):>8s}'
        f'  {_fmt(sum(s.enan_prod for s in data.steps)):>10s}'
        f'  {_fmt(data.total_rotobond + sum(s.enan_ts + s.enan_prod for s in data.steps)):>9s}'
    )
    lines.append(f'  {sep}')

    if data.pca > 0:
        lines.append(f'  {"Final PCA":28s}  {_fmt(data.pca):>8s} s  {_pct(data.pca, data.total_elapsed):>6s}')
        lines.append(f'  {sep}')

    enan_total = data.total_enan_phases
    lines.append('')
    lines.append(f'  {"Breakdown":40s} {"Time (s)":>10s} {"% Total":>8s}')
    lines.append(f'  {"─"*60}')
    lines.append(f'  {"  RotoBOND (NEB)":40s} {_fmt(data.total_rotobond):>10s} {_pct(data.total_rotobond, data.total_elapsed):>8s}')
    lines.append(f'  {"  EnAn (init + ts + prod + pca)":40s} {_fmt(enan_total):>10s} {_pct(enan_total, data.total_elapsed):>8s}')
    lines.append(f'  {"  Misc + InitCheck + Compilation":40s} {_fmt(data.overhead):>10s} {_pct(data.overhead, data.total_elapsed):>8s}')
    lines.append(f'  {"─"*60}')
    lines.append(f'  {"  Total elapsed":40s} {_fmt(data.total_elapsed):>10s} {"100.0%":>8s}')

    return '\n'.join(lines)


def format_detailed_table(data: TimingData) -> str:
    """Format the timing table followed by the rotobond sub-step breakdown.

    Args:
        data: Parsed timing data, optionally with ``rotobond_subtiming``.

    Returns:
        Formatted multi-line table.

    """
    lines = [format_table(data)]

    lines.append('')
    lines.append(f'  {"ROTOBOND SUB-STEP BREAKDOWN (avg per conformer)":^70s}')
    lines.append(f'  {"─"*74}')

    for step_key, conf_timings in sorted(data.rotobond_subtiming.items()):
        n = len(conf_timings)
        avg_top = sum(c.topology for c in conf_timings) / n
        avg_reac = sum(c.reactant_opt for c in conf_timings) / n
        avg_neb = sum(c.neb for c in conf_timings) / n
        avg_tot = sum(c.total for c in conf_timings) / n

        lines.append('')
        lines.append(f'  {step_key:25s}  (avg over {n:2d} confs)')
        lines.append(f'    {"Topology":22s}  {_fmt(avg_top):>8s} s  {_pct(avg_top, avg_tot):>6s}')
        lines.append(f'    {"Reactant opt":22s}  {_fmt(avg_reac):>8s} s  {_pct(avg_reac, avg_tot):>6s}')
        lines.append(f'    {"NEB":22s}  {_fmt(avg_neb):>8s} s  {_pct(avg_neb, avg_tot):>6s}')
        lines.append(f'    {"Total":22s}  {_fmt(avg_tot):>8s} s  {_pct(avg_tot, avg_tot):>6s}')

    return '\n'.join(lines)


def main() -> None:
    """Run the ``rot8_timing`` command-line program."""
    parser = argparse.ArgumentParser(
        description='Extract timing breakdown from rot8 run logs.'
    )
    parser.add_argument('workdir', nargs='?', default='.',
                        help='Working directory (default: current)')
    parser.add_argument('--json', action='store_true',
                        help='Export timing data as JSON')
    parser.add_argument('--detailed', action='store_true',
                        help='Parse rotobond sub-step logs for finer breakdown')
    parser.add_argument('--log', default='rot8.out',
                        help='rot8 log filename inside workdir (default: rot8.out)')
    args = parser.parse_args()

    workdir = Path(args.workdir).resolve()
    log_path = workdir / args.log

    if not log_path.is_file():
        print(f'[ERROR] {args.log} not found in {workdir}')
        sys.exit(1)

    data = parse_rot8_out(str(log_path))

    if args.detailed:
        data.rotobond_subtiming = scan_rotobond_subtiming(str(workdir))

    output = format_table(data)
    print(output)

    if args.json:
        out = {
            'pca': data.pca,
            'total_elapsed': data.total_elapsed,
            'has_freeze': data.has_freeze,
            'steps': [asdict(s) for s in data.steps],
            'breakdown': {
                'rotobond': data.total_rotobond,
                'enan': data.total_enan_phases,
                'overhead': data.overhead,
            },
        }
        json_path = workdir / 'timing_summary.json'
        with open(json_path, 'w') as f:
            json.dump(out, f, indent=2)
        print(f'  Written {json_path}')


if __name__ == '__main__':
    main()
