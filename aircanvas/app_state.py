from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Tuple


Color = Tuple[int, int, int]


class AppMode(str, Enum):
    DRAW = "DRAW"
    CALCULATOR = "CALCULATOR"


class Tool(str, Enum):
    PEN = "PEN"
    ERASER = "ERASER"
    PAUSED = "PAUSED"


@dataclass
class InteractionState:
    mode: AppMode = AppMode.DRAW
    tool: Tool = Tool.PEN
    color: Color = (255, 255, 255)
    brush_size: int = 14
    palette_active: bool = False

    @property
    def drawing_enabled(self) -> bool:
        return self.tool in {Tool.PEN, Tool.ERASER}

    def set_mode(self, mode: AppMode) -> None:
        self.mode = mode
        self.tool = Tool.PEN
        self.palette_active = False

    def set_tool(self, tool: Tool) -> None:
        self.tool = tool

