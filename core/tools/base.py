"""Minimal tool-adapter interface for ForgeStation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Protocol

import numpy as np


@dataclass(frozen=True)
class ToolLoadContext:
    """Arguments for :meth:`ToolAdapter.load` — manifest preset and/or node config."""

    preset: str | None = None
    config: dict[str, Any] | None = field(default=None, compare=False)

    @classmethod
    def from_preset(cls, preset: str) -> ToolLoadContext:
        return cls(preset=preset)

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> ToolLoadContext:
        return cls(config=dict(config))

    @classmethod
    def empty(cls) -> ToolLoadContext:
        return cls()


class LoadedTool(Protocol):
    image_size: int
    default_threshold: Optional[float]

    def infer(self, roi_bgr: np.ndarray) -> tuple[float, np.ndarray]: ...


class ToolAdapter(Protocol):
    name: str

    def list_presets(self) -> list[str]: ...

    def load(self, ctx: ToolLoadContext) -> LoadedTool: ...
