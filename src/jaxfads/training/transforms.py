"""Contracts and registry for trainer-owned model transformations."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

from omegaconf import OmegaConf

_MODEL_TRANSFORMATIONS: dict[str, Callable[..., Any]] = {}


class ModelTransformation(Protocol):
    """One ordered, trainer-owned model transformation."""

    def initialize(self, model, *, key) -> Any: ...

    def __call__(self, model, batch, forward, *, key) -> Any: ...

    def frozen_paths(self, model) -> list[str]: ...


def register_model_transformation(name: str) -> Callable:
    """Register a trainer-owned model transformation factory by config name."""

    def decorator(factory: Callable[..., Any]) -> Callable[..., Any]:
        _MODEL_TRANSFORMATIONS[name] = factory
        return factory

    return decorator


def build_model_transformation(spec) -> ModelTransformation:
    """Resolve and instantiate a registered model transformation from config."""
    raw = (
        OmegaConf.to_container(spec, resolve=True)
        if OmegaConf.is_config(spec)
        else dict(spec)
    )
    if not isinstance(raw, dict):
        raise TypeError(f"model_transformation spec must be a mapping, got {spec!r}")
    kwargs = {str(k): v for k, v in raw.items()}
    name = kwargs.pop("name", None)
    factory = _MODEL_TRANSFORMATIONS.get(name)
    if factory is None:
        raise ValueError(f"Unknown model_transformation: {name!r}")
    return factory(**kwargs)


__all__ = [
    "ModelTransformation",
    "build_model_transformation",
    "register_model_transformation",
]
