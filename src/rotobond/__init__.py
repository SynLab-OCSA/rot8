"""rotobond — Standalone NEB rotational barrier search.

This package provides the core workflow for running rotational barrier
searches using the NEB method, including topology analysis, geometry
transformations, and calculator integration.
"""

from rotobond.cli import main, run
from rotobond.parse_arguments import parse_arguments
from rotobond.core.workflow import Rot8Workflow
from rotobond.core.topology import get_topology_constraints, get_moving_fragment, get_chemical_bonds
from rotobond.core.transform import apply_rodrigues_rotation
from rotobond.managers.config import WorkflowSettings, get_dynamic_methods
from rotobond.managers.neb_manager import NEBManager
from rotobond.managers.optimization_manager import OptimizationManager
from rotobond.logger.logger import Logger
from rotobond.logger.create_log import create_logger
from rotobond.utils.constants import DEBUG, EV_TO_KCAL
