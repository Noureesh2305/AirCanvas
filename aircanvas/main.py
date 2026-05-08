from __future__ import annotations

import os
import sys
import time
from datetime import datetime
from typing import List, Optional, Tuple

import cv2

from app_state import AppMode, Tool
from calculator_engine import CalculatorEngine
from drawing_engine import DrawingEngine, draw_on_canvas, erase_on_canvas, save_canvas
from gesture_controller import COLOR_SELECT_COOLDOWN_SECONDS, GestureController, select_color
from hand_tracker import HandResult, HandTracker
from shape_recognition import ShapeRecognizer
from ui_overlay import OverlayState, draw_overlay, find_palette_color

WINDOW_NAME = "AirCanvas AI"
DEFAULT_CAMERA_MAX_INDEX = 4
MESSAGE_DURATION_SECONDS = 1.8


def smooth_point(previous: Optional[Tuple[int, int]], current: Tuple[int, int], alpha: float = 0.65) -> Tuple[int, int]:
    if previous is None:
        return current
    x = int(alpha * current[0] + (1 - alpha) * previous[0])
    y = int(alpha * current[1] + (1 - alpha) * previous[1])
    return x, y


def pick_hand(hands: List[HandResult], handedness: str) -> Optional[HandResult]:
    matches = [hand for hand in hands if hand.handedness == handedness]
    if not matches:
        return None
    return max(matches, key=lambda hand: hand.score)


def open_camera(preferred_index: Optional[int] = None, max_index: int = DEFAULT_CAMERA_MAX_INDEX):
    if preferred_index is not None:
        cap = cv2.VideoCapture(preferred_index)
        if cap.isOpened():
            success, frame = cap.read()
            if success:
                print(f"Opened webcam at device index {preferred_index}.")
                return cap, frame
            cap.release()
        print(f"Failed to open webcam at camera index {preferred_index}. Trying automatic detection.")

    for device_index in range(max_index + 1):
        cap = cv2.VideoCapture(device_index)
        if not cap.isOpened():
            continue
        success, frame = cap.read()
        if success:
            print(f"Opened webcam at device index {device_index}.")
            return cap, frame
        cap.release()

    raise RuntimeError(
        "Could not open or read from any webcam device. "
        "Check camera permissions, ensure a webcam is connected, or try a different device index."
    )


def make_directories(base_dir: str) -> Tuple[str, str]:
    saved_dir = os.path.join(base_dir, "saved_drawings")
    model_dir = os.path.join(base_dir, "models")
    os.makedirs(saved_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    return saved_dir, model_dir


def main() -> None:
    base_dir = os.path.dirname(__file__)
    saved_dir, model_dir = make_directories(base_dir)

    camera_index = None
    if len(sys.argv) > 1:
        try:
            camera_index = int(sys.argv[1])
        except ValueError:
            print("Camera index must be an integer. Falling back to automatic detection.")

    cap, frame = open_camera(camera_index)
    frame = cv2.flip(frame, 1)
    height, width = frame.shape[:2]

    tracker = HandTracker(max_num_hands=2)
    controller = GestureController()
    drawing = DrawingEngine(width, height)
    calculator = CalculatorEngine(model_dir=model_dir)
    shape_recognizer = ShapeRecognizer()
    overlay_state = OverlayState(
        mode=controller.tool_state.mode.value,
        tool=controller.tool_state.tool.value,
        color=controller.tool_state.color,
        brush_size=controller.tool_state.brush_size,
    )

    smoothed_draw_point: Optional[Tuple[int, int]] = None
    saved_path: Optional[str] = None
    message_expires_at = 0.0
    fps = 0.0
    last_frame_at = time.monotonic()

    print("AirCanvas AI started.")
    print("Right hand draws | Left hand controls.")
    print("Left gestures: thumb up=save, open palm=clear/evaluate, three fingers=color, four fingers=calculator mode, two fingers=draw mode, pinch=brush size.")
    print("Right gestures: index only=draw, index+middle=eraser, fist=pause and finish stroke.")
    print("Keyboard: q=quit, s=save, c=clear, e=eraser, -/+ brush size, d=draw mode, m=calculator mode.")

    try:
        while True:
            success, frame = cap.read()
            if not success:
                break

            frame = cv2.flip(frame, 1)
            height, width = frame.shape[:2]
            drawing.update_size(width, height)

            hands = tracker.detect_hands(frame)
            right_hand = pick_hand(hands, "Right")
            left_hand = pick_hand(hands, "Left")
            now = time.monotonic()
            frame_delta = max(now - last_frame_at, 1e-6)
            last_frame_at = now
            instant_fps = 1.0 / frame_delta
            fps = instant_fps if fps == 0.0 else (0.9 * fps + 0.1 * instant_fps)

            overlay_state.mode = controller.tool_state.mode.value
            overlay_state.tool = controller.tool_state.tool.value
            overlay_state.color = controller.tool_state.color
            overlay_state.brush_size = controller.tool_state.brush_size
            overlay_state.expression = calculator.expression
            overlay_state.result = calculator.result
            overlay_state.fps = fps
            if message_expires_at < now:
                overlay_state.message = ""

            if left_hand is not None:
                left_states = controller.get_finger_states(left_hand.landmarks, left_hand.handedness)
                left_raw_gesture = controller.identify_gesture(left_states, left_hand.landmarks, left_hand.handedness)
                left_stable = controller.update_stable_gesture("Left", left_raw_gesture)
                left_action = controller.update_left_controls(
                    left_stable.active,
                    left_hand.landmarks,
                    just_activated=left_stable.just_activated,
                )
                overlay_state.left_gesture = left_stable.active
                overlay_state.left_hold = left_stable.progress

                if left_action.brush_size is not None:
                    controller.tool_state.brush_size = left_action.brush_size
                    overlay_state.message = f"Brush size {left_action.brush_size}"
                    message_expires_at = now + MESSAGE_DURATION_SECONDS

                if left_action.palette_active:
                    controller.tool_state.palette_active = True
                    overlay_state.palette_active = True
                    overlay_state.pointer = left_hand.index_tip
                    selected_color = find_palette_color(left_hand.index_tip)
                    if selected_color is not None and controller.can_fire("Left", "color_select", COLOR_SELECT_COOLDOWN_SECONDS):
                        select_color(controller, selected_color)
                        overlay_state.selected_color = selected_color
                        overlay_state.message = "Color selected"
                        message_expires_at = now + MESSAGE_DURATION_SECONDS
                else:
                    controller.tool_state.palette_active = False
                    overlay_state.palette_active = False
                    overlay_state.pointer = None

                if left_action.save_requested:
                    saved_path = save_canvas(drawing, saved_dir)
                    overlay_state.message = "Drawing Saved"
                    message_expires_at = now + MESSAGE_DURATION_SECONDS

                if left_action.clear_requested:
                    drawing.clear()
                    calculator.reset()
                    overlay_state.message = "Canvas cleared"
                    message_expires_at = now + MESSAGE_DURATION_SECONDS

                if left_action.calculator_mode_requested:
                    controller.tool_state.set_mode(AppMode.CALCULATOR)
                    drawing.finish_stroke()
                    smoothed_draw_point = None
                    overlay_state.message = "Calculator mode"
                    message_expires_at = now + MESSAGE_DURATION_SECONDS

                if left_action.drawing_mode_requested:
                    controller.tool_state.set_mode(AppMode.DRAW)
                    drawing.finish_stroke()
                    smoothed_draw_point = None
                    overlay_state.message = "Drawing mode"
                    message_expires_at = now + MESSAGE_DURATION_SECONDS

                if left_action.evaluate_requested:
                    _, status = calculator.evaluate()
                    overlay_state.message = status
                    message_expires_at = now + MESSAGE_DURATION_SECONDS
            else:
                controller.reset_hand("Left")
                controller.tool_state.palette_active = False
                overlay_state.palette_active = False
                overlay_state.pointer = None
                overlay_state.left_gesture = "none"
                overlay_state.left_hold = 0.0

            if right_hand is not None:
                right_states = controller.get_finger_states(right_hand.landmarks, right_hand.handedness)
                right_raw_gesture = controller.identify_gesture(right_states, right_hand.landmarks, right_hand.handedness)
                right_stable = controller.update_stable_gesture("Right", right_raw_gesture)
                right_action = controller.update_right_drawing(right_stable.active)
                right_gesture = right_stable.active
                overlay_state.right_gesture = right_gesture
                overlay_state.right_hold = right_stable.progress

                if right_gesture == "fist":
                    stroke_image = drawing.finish_stroke()
                    smoothed_draw_point = None
                    if controller.tool_state.mode == AppMode.CALCULATOR and stroke_image is not None:
                        character = calculator.capture_expression(stroke_image)
                        if character is not None:
                            calculator.append_character(character)
                            overlay_state.message = f"Recognized: {character}"
                        else:
                            overlay_state.message = "Character not recognized"
                        message_expires_at = now + MESSAGE_DURATION_SECONDS
                    elif controller.tool_state.mode == AppMode.DRAW and stroke_image is not None:
                        shape = shape_recognizer.recognize(stroke_image)
                        if shape is not None:
                            overlay_state.message = f"Shape: {shape}"
                            message_expires_at = now + MESSAGE_DURATION_SECONDS
                elif right_action.stable and controller.tool_state.tool == Tool.PEN and right_gesture == "index_only":
                    smoothed_draw_point = smooth_point(smoothed_draw_point, right_hand.index_tip)
                    draw_on_canvas(drawing, smoothed_draw_point, controller.tool_state)
                elif (
                    right_action.stable
                    and controller.tool_state.mode == AppMode.DRAW
                    and controller.tool_state.tool == Tool.ERASER
                    and right_gesture == "index_middle"
                ):
                    smoothed_draw_point = smooth_point(smoothed_draw_point, right_hand.index_tip)
                    erase_on_canvas(drawing, smoothed_draw_point, controller.tool_state)
                else:
                    drawing.finish_stroke()
                    smoothed_draw_point = None
            else:
                controller.reset_hand("Right")
                drawing.finish_stroke()
                smoothed_draw_point = None
                overlay_state.right_gesture = "none"
                overlay_state.right_hold = 0.0

            output = drawing.overlay_on(frame)
            output = draw_overlay(output, overlay_state)
            tracker.draw_landmarks(output, hands)

            cv2.imshow(WINDOW_NAME, output)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                saved_path = save_canvas(drawing, saved_dir)
                overlay_state.message = "Drawing Saved"
                message_expires_at = now + MESSAGE_DURATION_SECONDS
            if key == ord("c"):
                drawing.clear()
                calculator.reset()
                overlay_state.message = "Canvas cleared"
                message_expires_at = now + MESSAGE_DURATION_SECONDS
            if key == ord("e"):
                controller.tool_state.set_tool(Tool.ERASER)
                overlay_state.message = "Eraser selected"
                message_expires_at = now + MESSAGE_DURATION_SECONDS
            if key in (ord("-"), ord("_")):
                controller.tool_state.brush_size = max(4, controller.tool_state.brush_size - 2)
                overlay_state.message = f"Brush size {controller.tool_state.brush_size}"
                message_expires_at = now + MESSAGE_DURATION_SECONDS
            if key in (ord("="), ord("+")):
                controller.tool_state.brush_size = min(80, controller.tool_state.brush_size + 2)
                overlay_state.message = f"Brush size {controller.tool_state.brush_size}"
                message_expires_at = now + MESSAGE_DURATION_SECONDS
            if key == ord("d"):
                controller.tool_state.set_mode(AppMode.DRAW)
                overlay_state.message = "Drawing mode"
                message_expires_at = now + MESSAGE_DURATION_SECONDS
            if key == ord("m"):
                controller.tool_state.set_mode(AppMode.CALCULATOR)
                overlay_state.message = "Calculator mode"
                message_expires_at = now + MESSAGE_DURATION_SECONDS

    finally:
        tracker.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
