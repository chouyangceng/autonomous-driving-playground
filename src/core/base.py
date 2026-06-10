"""Abstract base class for all path planners."""

from abc import ABC, abstractmethod
from typing import Any, Optional


class BasePlanner(ABC):
    """Every planner must implement plan() and report its name."""

    @abstractmethod
    def plan(self, start: Any, goal: Any) -> Optional[Any]:
        """Return a path from start to goal, or None if no path found."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable planner name for display/logging."""
