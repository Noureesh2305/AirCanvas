from __future__ import annotations

import cv2
import numpy as np
from dataclasses import dataclass
from typing import List, Optional, Tuple

Color = Tuple[int, int, int]

COLOR_PALETTE = [
    ((80, 40), (140, 100), (0, 0, 255)),
    ((150, 40), (210, 100), (0, 255, 0)),
    ((220, 40), (280, 100), (255, 0, 0)),
    ((290, 40), (350, 100), (0, 255, 255)),
    ((360, 40), (420, 100), (255, 255, 255)),
]


@dataclass
class OverlayState:
    mode: str = "DRAW"
    tool: str = "PEN"
    color: Color = (255, 255, 255)
    brush_size: int = 12
    expression: str = ""
    result: str = ""
    message: str = ""
    palette_active: bool = False
    selected_color: Color = (255, 255, 255)
    pointer: Optional[Tuple[int, int]] = None
    left_gesture: str = "none"
    right_gesture: str = "none"
    left_hold: float = 0.0
    right_hold: float = 0.0
    fps: float = 0.0


def draw_overlay(frame: np.ndarray, state: OverlayState) -> np.ndarray:
    overlay = frame.copy()
    height, width = frame.shape[:2]

    cv2.rectangle(overlay, (0, 0), (width, 116), (24, 24, 24), cv2.FILLED)
    cv2.rectangle(overlay, (0, 116), (width, 170), (42, 42, 42), cv2.FILLED)

    cv2.putText(
        overlay,
        f"Mode: {state.mode}",
        (16, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        overlay,
        f"Tool: {state.tool}",
        (16, 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (220, 220, 220),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        overlay,
        f"Color: {state.color}",
        (16, 86),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        overlay,
        f"Brush: {state.brush_size}",
        (300, 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (220, 220, 220),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        overlay,
        f"FPS: {state.fps:.1f}",
        (300, 88),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (200, 230, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        overlay,
        f"L: {state.left_gesture} {int(state.left_hold * 100)}%   R: {state.right_gesture} {int(state.right_hold * 100)}%",
        (460, 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        overlay,
        f"Expression: {state.expression or 'None'}",
        (16, 138),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        overlay,
        f"Result: {state.result or 'Waiting...'}",
        (16, 162),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )

    if state.message:
        cv2.putText(
            overlay,
            state.message,
            (16, height - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (100, 255, 120),
            2,
            cv2.LINE_AA,
        )

    if state.palette_active:
        draw_color_palette(overlay, state)

    return cv2.addWeighted(overlay, 0.85, frame, 0.15, 0)


def draw_color_palette(frame: np.ndarray, state: OverlayState) -> None:
    for index, (start, end, color) in enumerate(COLOR_PALETTE):
        x1, y1 = start
        x2, y2 = end
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, cv2.FILLED)
        border = (255, 255, 255) if color == state.selected_color else (200, 200, 200)
        cv2.rectangle(frame, (x1, y1), (x2, y2), border, 2)
        cv2.putText(
            frame,
            str(index + 1),
            (x1 + 8, y2 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255) if color != (255, 255, 255) else (0, 0, 0),
            2,
            cv2.LINE_AA,
        )

    if state.pointer is not None:
        cv2.circle(frame, state.pointer, 12, (255, 255, 255), 2, cv2.LINE_AA)


def find_palette_color(point: Tuple[int, int]) -> Optional[Color]:
    x, y = point
    for start, end, color in COLOR_PALETTE:
        x1, y1 = start
        x2, y2 = end
        if x1 <= x <= x2 and y1 <= y <= y2:
            return color
    return None
