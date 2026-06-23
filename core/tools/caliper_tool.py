"""Caliper tool adapter — no weights or manifest presets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from core.caliper import Measurement, ScanLine, measure_distance
from core.tools.base import ToolLoadContext


@dataclass
class CaliperLoadedTool:
    """Stateless caliper distance measurer exposed through a loaded-tool interface."""

    edge_select: Literal["outer", "widest", "inner", "first_pair", "strongest_two"] = "outer"
    polarity: Literal["any", "rising", "falling"] = "any"
    min_strength: float = 10.0

    def measure(self, bgr: np.ndarray, config: dict) -> Measurement | None:
        return measure_distance(
            bgr,
            scan_line=ScanLine(
                start=(float(config.get("x1", 0.1)), float(config.get("y1", 0.5))),
                end=(float(config.get("x2", 0.9)), float(config.get("y2", 0.5))),
                band_width=max(1, int(config.get("band_width", 3))),
            ),
            edge_select=str(config.get("edge_select", self.edge_select)),  # type: ignore[arg-type]
            polarity=str(config.get("polarity", self.polarity)),  # type: ignore[arg-type]
            min_strength=float(config.get("min_strength", self.min_strength)),
        )


class CaliperTool:
    name = "Caliper"

    def list_presets(self) -> list[str]:
        return []

    def load(self, ctx: ToolLoadContext) -> CaliperLoadedTool:
        del ctx
        return CaliperLoadedTool()
