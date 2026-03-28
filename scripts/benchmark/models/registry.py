"""
Model registry: lookup model classes by string name.

Models can register themselves via the @register decorator or be
registered explicitly with register_model().
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Type

from .base import BaseModel

_REGISTRY: Dict[str, Type[BaseModel]] = {}


def register(name: str) -> Callable:
    """Decorator to register a model class under a given name."""
    def decorator(cls: Type[BaseModel]) -> Type[BaseModel]:
        _REGISTRY[name] = cls
        return cls
    return decorator


def register_model(name: str, cls: Type[BaseModel]) -> None:
    """Explicitly register a model class."""
    _REGISTRY[name] = cls


def get_model(name: str, params: Optional[Dict[str, Any]] = None) -> BaseModel:
    """Instantiate a registered model by name."""
    if name not in _REGISTRY:
        raise KeyError(
            f"Model '{name}' not found in registry. "
            f"Available: {list(_REGISTRY.keys())}"
        )
    return _REGISTRY[name](params=params)


def list_models() -> list[str]:
    """Return names of all registered models."""
    return sorted(_REGISTRY.keys())
