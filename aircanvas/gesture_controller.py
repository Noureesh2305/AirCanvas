from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from app_state import AppMode, Color, InteractionState, Tool

Point = Tuple[int, int]
GESTURE_HOLD_FRAMES = 8
GESTURE_COOLDOWN_SECONDS = 1.0
COLOR_SELECT_COOLDOWN_SECONDS = 0.6
PINCH_MAX_DISTANCE = 160
BRUSH_SIZE_MIN = 4
BRUSH_SIZE_MAX = 80


@dataclass
class StableGesture:
    raw: str = "none"
    active: str = "none"
    candidate: str = "none"
    frames: int = 0
    progress: float = 0.0
    just_activated: bool = False


@dataclass
class ControlAction:
    gesture: str
    stable: bool = False
    save_requested: bool = False
    clear_requested: bool = False
    calculator_mode_requested: bool = False
    drawing_mode_requested: bool = False
    palette_active: bool = False
    brush_size: Optional[int] = None
    selected_color: Optional[Color] = None
    evaluate_requested: bool = False
    pause_requested: bool = False
    tool_changed: bool = False


@dataclass
class GestureController:
    state: InteractionState = field(default_factory=InteractionState)
    hold_frames: int = GESTURE_HOLD_FRAMES
    cooldown_seconds: float = GESTURE_COOLDOWN_SECONDS

    def __post_init__(self) -> None:
        self.last_action_at: Dict[str, float] = {}
        self.trackers: Dict[str, StableGesture] = {
            "Left": StableGesture(),
            "Right": StableGesture(),
        }

    @property
    def tool_state(self) -> InteractionState:
        return self.state

    def get_finger_states(self, landmarks: Dict[int, Point], handedness: str) -> List[bool]:
        thumb_tip_x = landmarks[4][0]
        thumb_ip_x = landmarks[3][0]

        if handedness == "Right":
            thumb_up = thumb_tip_x < thumb_ip_x
        else:
            thumb_up = thumb_tip_x > thumb_ip_x

        return [
            thumb_up,
            landmarks[8][1] < landmarks[6][1],
            landmarks[12][1] < landmarks[10][1],
            landmarks[16][1] < landmarks[14][1],
            landmarks[20][1] < landmarks[18][1],
        ]

    def get_thumb_index_distance(self, landmarks: Dict[int, Point]) -> float:
        return float(math.dist(landmarks[4], landmarks[8]))

    def identify_gesture(
        self,
        finger_states: List[bool],
        landmarks: Optional[Dict[int, Point]] = None,
        handedness: str = "Right",
    ) -> str:
        thumb, index, middle, ring, pinky = finger_states
        raised_count = sum(finger_states)

        if raised_count == 0:
            return "fist"
        if finger_states == [True, False, False, False, False]:
            return "thumb_up"
        if index and not thumb and not middle and not ring and not pinky:
            return "index_only"
        if index and middle and not thumb and not ring and not pinky:
            return "index_middle"
        if index and middle and ring and not thumb and not pinky:
            return "three_fingers"
        if index and middle and ring and pinky and not thumb:
            return "four_fingers"
        if thumb and index and not middle and not ring and not pinky:
            if landmarks is not None and self.get_thumb_index_distance(landmarks) < PINCH_MAX_DISTANCE:
                return "pinch"
            return "thumb_index"
        if raised_count == 5:
            return "open_palm"
        return "unknown"

    def update_stable_gesture(self, handedness: str, raw_gesture: str) -> StableGesture:
        tracker = self.trackers.setdefault(handedness, StableGesture())
        tracker.raw = raw_gesture
        tracker.just_activated = False

        if raw_gesture != tracker.candidate:
            tracker.candidate = raw_gesture
            tracker.frames = 1
            tracker.progress = 1 / self.hold_frames
            return tracker

        tracker.frames += 1
        tracker.progress = min(1.0, tracker.frames / self.hold_frames)
        if tracker.frames >= self.hold_frames and tracker.active != raw_gesture:
            tracker.active = raw_gesture
            tracker.just_activated = True
        return tracker

    def reset_hand(self, handedness: str) -> None:
        self.trackers[handedness] = StableGesture()

    def _cooldown_key(self, handedness: str, action_name: str) -> str:
        return f"{handedness}:{action_name}"

    def can_fire(self, handedness: str, action_name: str, cooldown: Optional[float] = None) -> bool:
        cooldown = self.cooldown_seconds if cooldown is None else cooldown
        now = time.monotonic()
        key = self._cooldown_key(handedness, action_name)
        if now - self.last_action_at.get(key, 0.0) < cooldown:
            return False
        self.last_action_at[key] = now
        return True

    def update_left_controls(
        self,
        stable_gesture: str,
        landmarks: Optional[Dict[int, Point]] = None,
        just_activated: bool = False,
    ) -> ControlAction:
        action = ControlAction(gesture=stable_gesture, stable=stable_gesture not in {"none", "unknown"})
        self.state.palette_active = False

        if stable_gesture == "thumb_up" and just_activated and self.can_fire("Left", "save"):
            action.save_requested = True
        elif stable_gesture == "open_palm" and just_activated and self.can_fire("Left", "open_palm"):
            if self.state.mode == AppMode.CALCULATOR:
                action.evaluate_requested = True
            else:
                action.clear_requested = True
        elif (
            stable_gesture == "four_fingers"
            and just_activated
            and self.state.mode != AppMode.CALCULATOR
            and self.can_fire("Left", "calculator_mode")
        ):
            action.calculator_mode_requested = True
        elif (
            stable_gesture == "index_middle"
            and just_activated
            and self.state.mode != AppMode.DRAW
            and self.can_fire("Left", "drawing_mode")
        ):
            action.drawing_mode_requested = True
        elif stable_gesture == "three_fingers":
            self.state.palette_active = True
            action.palette_active = True
        elif stable_gesture == "pinch" and landmarks is not None:
            brush_size = int(self.get_thumb_index_distance(landmarks) / 2)
            action.brush_size = max(BRUSH_SIZE_MIN, min(BRUSH_SIZE_MAX, brush_size))

        return action

    def update_right_drawing(self, stable_gesture: str) -> ControlAction:
        action = ControlAction(gesture=stable_gesture, stable=stable_gesture not in {"none", "unknown"})

        if stable_gesture == "fist":
            self.state.set_tool(Tool.PAUSED)
            action.pause_requested = True
            action.tool_changed = True
        elif stable_gesture == "index_only":
            self.state.set_tool(Tool.PEN)
            action.tool_changed = True
        elif stable_gesture == "index_middle" and self.state.mode == AppMode.DRAW:
            self.state.set_tool(Tool.ERASER)
            action.tool_changed = True
        else:
            self.state.set_tool(Tool.PAUSED)

        return action

    def change_brush_size(self, size: int) -> None:
        self.state.brush_size = max(BRUSH_SIZE_MIN, min(BRUSH_SIZE_MAX, size))

    def select_color(self, color: Color) -> None:
        self.state.color = color
        self.state.set_tool(Tool.PEN)


def get_finger_states(hand_landmarks, handedness: str = "Right") -> List[bool]:
    return GestureController().get_finger_states(hand_landmarks, handedness)


def identify_gesture(
    finger_states: List[bool],
    landmarks: Optional[Dict[int, Point]] = None,
    handedness: str = "Right",
) -> str:
    return GestureController().identify_gesture(finger_states, landmarks, handedness)


def select_color(controller: GestureController, color: Color) -> None:
    controller.select_color(color)
