"""Reading and writing networks as JSON or YAML.

Schema
------
::

    {
      "nodes":   [{"name": "A", "baseline": 0.3, "persistence": 0.5}],
      "actions": [{"name": "X", "schedule": [[2, 10]], "p_on": 1.0, "p_off": 0.0}],
      "arcs":    [{"parent": "X", "child": "A", "h": 0.7, "g": 0.0, "delay": 1,
                   "profile": {"type": "exponential_decay", "rate": 0.2}}]
    }

``persistence`` is a number (same retention for both states) or
``{"on": .., "off": ..}``. ``schedule`` entries are ``[start, end]`` with
``end`` ``null`` for "forever". ``profile`` is optional; see
:mod:`tincast.influence`.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Mapping

from .exceptions import ModelError
from .influence import ConstantProfile, profile_from_dict
from .model import TIN, ActionNode, EventNode


def tin_from_dict(spec: Mapping[str, Any]) -> TIN:
    """Build a :class:`~tincast.model.TIN` from a dictionary.

    Parameters
    ----------
    spec : mapping
        Dictionary following the schema in the module docstring.

    Returns
    -------
    TIN
        A validated network.

    Raises
    ------
    ModelError
        For missing keys or invalid values.
    """
    from .model import Persistence

    tin = TIN()
    try:
        for nd in spec.get("nodes", []):
            tin.add_event(nd["name"], nd.get("baseline", 0.5), Persistence.from_obj(nd.get("persistence")))
        for ad in spec.get("actions", []):
            schedule = [tuple(iv) for iv in ad.get("schedule", [[0, None]])]
            tin.add_action(ad["name"], schedule, ad.get("p_on", 1.0), ad.get("p_off", 0.0))
        for ar in spec.get("arcs", []):
            profile = profile_from_dict(ar["profile"]) if "profile" in ar else None
            tin.connect(ar["parent"], ar["child"], ar["h"], ar.get("g", 0.0), ar.get("delay", 0), profile)
    except KeyError as exc:
        raise ModelError(f"missing required key {exc} in model specification") from exc
    tin.validate()
    return tin


def tin_to_dict(tin: TIN) -> Dict[str, Any]:
    """Convert a network to the dictionary form accepted by :func:`tin_from_dict`.

    Raises
    ------
    ModelError
        If an arc uses a profile that cannot be serialised.
    """
    nodes: List[Dict[str, Any]] = []
    actions: List[Dict[str, Any]] = []
    for node in tin:
        if isinstance(node, ActionNode):
            actions.append(
                {
                    "name": node.name,
                    "schedule": [[iv.start, iv.end] for iv in node.schedule],
                    "p_on": node.p_on,
                    "p_off": node.p_off,
                }
            )
        else:
            assert isinstance(node, EventNode)
            entry: Dict[str, Any] = {"name": node.name, "baseline": node.baseline}
            if not node.persistence.is_memoryless:
                entry["persistence"] = node.persistence.to_obj()
            nodes.append(entry)
    arcs: List[Dict[str, Any]] = []
    for a in tin.arcs:
        entry = {"parent": a.parent, "child": a.child, "h": a.h, "g": a.g, "delay": a.delay}
        if not isinstance(a.profile, ConstantProfile):
            entry["profile"] = a.profile.to_dict()
        arcs.append(entry)
    return {"nodes": nodes, "actions": actions, "arcs": arcs}


def load_tin(path: str) -> TIN:
    """Load a network from a JSON or YAML file (chosen by extension).

    Parameters
    ----------
    path : str
        File path ending in ``.json``, ``.yaml`` or ``.yml``.

    Returns
    -------
    TIN
    """
    with open(path, encoding="utf-8") as fh:
        if path.endswith((".yaml", ".yml")):
            import yaml  # optional dependency

            return tin_from_dict(yaml.safe_load(fh))
        return tin_from_dict(json.load(fh))


def save_tin(tin: TIN, path: str) -> None:
    """Write a network to a JSON or YAML file (chosen by extension)."""
    data = tin_to_dict(tin)
    with open(path, "w", encoding="utf-8") as fh:
        if path.endswith((".yaml", ".yml")):
            import yaml  # optional dependency

            yaml.safe_dump(data, fh, sort_keys=False)
        else:
            json.dump(data, fh, indent=2)
            fh.write("\n")
