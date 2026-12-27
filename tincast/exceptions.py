"""Exception hierarchy for :mod:`tincast`.

All exceptions derive from :class:`TINError`. Those raised for invalid input
also derive from :class:`ValueError` so that generic ``except ValueError``
handlers keep working.
"""

from __future__ import annotations


class TINError(Exception):
    """Base class for every error raised by :mod:`tincast`."""


class ModelError(TINError, ValueError):
    """The network definition is invalid (bad range, duplicate name, ...)."""


class CycleError(ModelError):
    """The zero-delay part of the network contains a cycle."""


class EvidenceError(TINError, ValueError):
    """Observations are malformed or refer to unknown nodes or times."""


class ImpossibleEvidenceError(EvidenceError):
    """The observations have probability zero under the model."""


class IntractableError(TINError, ValueError):
    """An exact computation would exceed the configured size limits."""
