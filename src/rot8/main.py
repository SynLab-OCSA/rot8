"""Entry point of the ``rot8`` command-line program."""

import multiprocessing
import sys
from rot8.cli import parse_arguments
from rot8.core.orchestrator import Orchestrator, Rot8Abort


def main() -> None:
    """Run the rot8 orchestrator workflow."""
    multiprocessing.set_start_method("spawn", force=True)
    args = parse_arguments()
    orchestrator = Orchestrator(args)
    try:
        orchestrator.run()
    except Rot8Abort:
        sys.exit(1)


if __name__ == "__main__":
    main()
