"""Optional model adapters; importing mica does not import model dependencies."""

from .uma import FEATURE_COLUMNS, UMAAdapter

__all__ = ["FEATURE_COLUMNS", "UMAAdapter"]
