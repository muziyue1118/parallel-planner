"""Offline distributed training planner."""

__version__ = "0.4.1"


def __getattr__(name):
    if name in ("bound", "solve", "replay", "compare", "sweep"):
        from . import api

        return getattr(api, name)
    raise AttributeError(name)
