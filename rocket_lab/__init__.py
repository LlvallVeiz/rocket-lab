"""rocket-lab: rocket propulsion, staging and 2D ascent simulation.

Built from scratch around the Tsiolkovsky rocket equation, multi-stage
delta-v accounting with a grid-search staging optimizer, an exponential
atmosphere, and an RK4 two-dimensional (flat-Earth) ascent integrator.
"""

from .atmosphere import density, gravity, speed_of_sound
from .constants import EARTH_RADIUS_M, G0
from .propulsion import burn_time, delta_v, mass_flow_rate, thrust
from .staging import (
    Stage,
    multistage_breakdown,
    multistage_delta_v,
    optimize_staging,
)
from .trajectory import RocketStage, SimConfig, demo_vehicle, simulate

__version__ = "1.0.0"

__all__ = [
    "EARTH_RADIUS_M",
    "G0",
    "RocketStage",
    "SimConfig",
    "Stage",
    "__version__",
    "burn_time",
    "delta_v",
    "demo_vehicle",
    "density",
    "gravity",
    "mass_flow_rate",
    "multistage_breakdown",
    "multistage_delta_v",
    "optimize_staging",
    "simulate",
    "speed_of_sound",
    "thrust",
]
