"""rot8: rotational barrier search orchestrating rotobond and ensemble-analyzer."""

import importlib.metadata

try:
    # set by setuptools-scm from the git tag at build/install time
    __version__ = importlib.metadata.version("rot8")
except importlib.metadata.PackageNotFoundError:
    __version__ = "unknown"

from rot8.main import main
from rot8.cli import parse_arguments
from rot8.core.orchestrator import Orchestrator
from rot8.analysis.report import ReportGenerator
from rot8.logger import create_logger
