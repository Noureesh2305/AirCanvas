from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional, Tuple

import cv2
import numpy as np

from app_state import InteractionState, Tool

Point = Tuple[int, int]
Color = Tuple[int, int, int]
STROKE_CAPTURE_DISTANCE = 4


def capture_stroke(points: List[Point], point: Point, min_distance: int = STROKE_CAPTURE_DISTANCE) -> bool:
    if not points:
        points.append(point)
        return True

    distance = float(np.linalg.norm(np.subtract(point, points[-1])))
    if distance < min_distance:
        return False

    points.append(point)
    return True


def build_stroke_image(points: List[Point], size: Tuple[int, int] = (28, 28), padding: int = 20, thickness: int = 10) -> np.ndarray:
    if not points:
        return np.zeros(size, dtype=np.uint8)

    xs, ys = zip(*points)
    min_x, min_y, max_x, max_y = min(xs), min(ys), max(xs), max(ys)
    width = max_x - min_x + padding * 2
    height = max_y - min_y + padding * 2
    mask = np.zeros((height, width), dtype=np.uint8)

    shifted = [(x - min_x + padding, y - min_y + padding) for x, y in points]
    for start, end in zip(shifted, shifted[1:]):
        cv2.line(mask, start, end, 255, thickness, cv2.LINE_AA)
    cv2.circle(mask, shifted[0], max(thickness // 2, 3), 255, cv2.FILLED)
    cv2.circle(mask, shifted[-1], max(thickness // 2, 3), 255, cv2.FILLED)

    if mask.size == 0:
        return np.zeros(size, dtype=np.uint8)

    resized = cv2.resize(mask, size, interpolation=cv2.INTER_AREA)
    _, thresh = cv2.threshold(resized, 50, 255, cv2.THRESH_BINARY)
    return thresh


@dataclass
class DrawingEngine:
    width: int
    height: int

    def __post_init__(self) -> None:
        self.canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        self.previous_point: Optional[Point] = None
        self.stroke_points: List[Point] = []

    def update_size(self, width: int, height: int) -> None:
        if width == self.width and height == self.height:
            return

        resized = np.zeros((height, width, 3), dtype=np.uint8)
        copy_width = min(width, self.width)
        copy_height = min(height, self.height)
        resized[:copy_height, :copy_width] = self.canvas[:copy_height, :copy_width]
        self.width = width
        self.height = height
        self.canvas = resized
        self.reset_stroke()

    def draw_on_canvas(self, point: Point, tool_state: InteractionState) -> bool:
        if not tool_state.drawing_enabled or point is None:
            self.reset_stroke()
            return False

        if tool_state.tool == Tool.ERASER:
            self.erase(point, tool_state.brush_size)
            self.reset_stroke()
            return False

        capture_stroke(self.stroke_points, point)
        self._draw_segment(point, tool_state.color, tool_state.brush_size)
        return True

    def _draw_segment(self, point: Point, color: Color, thickness: int) -> None:
        if self.previous_point is None:
            self.previous_point = point
            cv2.circle(self.canvas, point, max(thickness // 2, 3), color, cv2.FILLED)
            return
        cv2.line(self.canvas, self.previous_point, point, color, thickness, cv2.LINE_AA)
        self.previous_point = point

    def erase(self, point: Point, brush_size: int) -> None:
        cv2.circle(self.canvas, point, max(brush_size, 16), (0, 0, 0), cv2.FILLED)

    def reset_stroke(self) -> None:
        self.previous_point = None
        self.stroke_points = []

    def finish_stroke(self) -> Optional[np.ndarray]:
        if not self.stroke_points:
            self.reset_stroke()
            return None
        stroke_image = build_stroke_image(self.stroke_points)
        self.reset_stroke()
        return stroke_image

    def clear(self) -> None:
        self.canvas[:] = 0
        self.reset_stroke()

    def overlay_on(self, frame: np.ndarray) -> np.ndarray:
        gray_canvas = cv2.cvtColor(self.canvas, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray_canvas, 10, 255, cv2.THRESH_BINARY)
        inverse_mask = cv2.bitwise_not(mask)
        frame_background = cv2.bitwise_and(frame, frame, mask=inverse_mask)
        drawing_foreground = cv2.bitwise_and(self.canvas, self.canvas, mask=mask)
        return cv2.add(frame_background, drawing_foreground)

    def save(self, path: Optional[str] = None) -> str:
        if path is None:
            path = f"aircanvas_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        cv2.imwrite(path, self.canvas)
        return path


def draw_on_canvas(engine: DrawingEngine, point: Point, tool_state: InteractionState) -> bool:
    return engine.draw_on_canvas(point, tool_state)


def erase_on_canvas(engine: DrawingEngine, point: Point, tool_state: InteractionState) -> None:
    engine.erase(point, tool_state.brush_size)


def change_brush_size(tool_state: InteractionState, size: int) -> None:
    tool_state.brush_size = max(4, min(80, size))


def select_color(tool_state: InteractionState, color: Color) -> None:
    tool_state.color = color


def save_canvas(engine: DrawingEngine, output_dir: str) -> str:
    from pathlib import Path
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    filename = f"drawing_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    path = Path(output_dir) / filename
    return engine.save(str(path))
