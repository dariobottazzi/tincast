"""tincast: Timed Influence Nets with CAST logic.

Build a network, simulate it forward, or revise its beliefs given evidence::

    >>> from tincast import TIN, Simulator, ExactInference, ExponentialDecay
    >>> tin = TIN()
    >>> _ = tin.add_action("strike", [(1, 4)])
    >>> _ = tin.add_event("effect", baseline=0.2, persistence=0.5)
    >>> _ = tin.connect("strike", "effect", h=0.8, delay=1, profile=ExponentialDecay(0.1))
    >>> result = Simulator(tin).run(steps=6)
    >>> post = ExactInference(tin, steps=6).posterior([("effect", 4, True)])
"""

from .aggregation import Aggregator, CastAggregator
from .diagrams import DrawioExporter, MermaidExporter, to_drawio, to_mermaid
from .exceptions import (
    CycleError,
    EvidenceError,
    ImpossibleEvidenceError,
    IntractableError,
    ModelError,
    TINError,
)
from .inference import ExactInference, Observation
from .influence import (
    ConstantProfile,
    CustomProfile,
    ExponentialDecay,
    InfluenceProfile,
    PiecewiseConstant,
    SaturatingRise,
)
from .io import load_tin, save_tin
from .model import TIN, ActionNode, Arc, EventNode, Interval, Persistence
from .results import Posterior, SimulationResult, Trajectory
from .simulation import Simulator, simulate

__version__ = "0.2.0"

__all__ = [
    "TIN",
    "ActionNode",
    "Aggregator",
    "Arc",
    "CastAggregator",
    "ConstantProfile",
    "CustomProfile",
    "CycleError",
    "DrawioExporter",
    "EventNode",
    "EvidenceError",
    "ExactInference",
    "ExponentialDecay",
    "ImpossibleEvidenceError",
    "InfluenceProfile",
    "Interval",
    "IntractableError",
    "MermaidExporter",
    "ModelError",
    "Observation",
    "Persistence",
    "PiecewiseConstant",
    "Posterior",
    "SaturatingRise",
    "SimulationResult",
    "Simulator",
    "TINError",
    "Trajectory",
    "load_tin",
    "save_tin",
    "simulate",
    "to_drawio",
    "to_mermaid",
]
