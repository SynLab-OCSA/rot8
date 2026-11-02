"""Runtime configuration constants for rotobond."""

import os

DEBUG: bool = bool(os.getenv("DEBUG"))

EV_TO_KCAL: float = 23.06054194532934
