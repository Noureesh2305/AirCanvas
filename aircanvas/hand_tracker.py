from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import cv2
import mediapipe as mp


Point = Tuple[int, int]


@dataclass(frozen=True)
class HandResult:
    """MediaPipe hand result converted into image-space coordinates."""

    handedness: str
    score: float
    landmarks: Dict[int, Point]
    raw_landmarks: object
    index_tip: Point


class HandTracker:
    """Detects up to two hands and preserves MediaPipe handedness labels."""

    INDEX_TIP_ID = 8

    def __init__(
        self,
        max_num_hands: int = 2,
        detection_confidence: float = 0.7,
        tracking_confidence: float = 0.7,
    ) -> None:
        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_num_hands,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
        )

    def detect_hands(self, frame) -> List[HandResult]:
        """Return all detected hands with landmarks, handedness, and confidence."""
        height, width = frame.shape[:2]
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)

        if not results.multi_hand_landmarks:
            return []

        detected_hands: List[HandResult] = []
        handedness_results = results.multi_handedness or []

        for index, hand_landmarks in enumerate(results.multi_hand_landmarks):
            handedness = "Unknown"
            score = 0.0
            if index < len(handedness_results):
                classification = handedness_results[index].classification[0]
                handedness = classification.label
                score = classification.score

            landmarks = {
                idx: (int(lm.x * width), int(lm.y * height))
                for idx, lm in enumerate(hand_landmarks.landmark)
            }

            detected_hands.append(
                HandResult(
                    handedness=handedness,
                    score=score,
                    landmarks=landmarks,
                    raw_landmarks=hand_landmarks,
                    index_tip=landmarks[self.INDEX_TIP_ID],
                )
            )

        return detected_hands

    def draw_landmarks(self, frame, hands: List[HandResult]) -> None:
        """Draw hand landmarks and handedness labels on the frame."""
        for hand in hands:
            color = (40, 220, 40) if hand.handedness == "Right" else (255, 180, 40)
            self.mp_draw.draw_landmarks(
                frame,
                hand.raw_landmarks,
                self.mp_hands.HAND_CONNECTIONS,
                self.mp_draw.DrawingSpec(color=color, thickness=2, circle_radius=2),
                self.mp_draw.DrawingSpec(color=color, thickness=2),
            )

            wrist = hand.landmarks.get(0, (12, 76))
            cv2.putText(
                frame,
                f"{hand.handedness} {hand.score:.2f}",
                (wrist[0] + 8, wrist[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
                cv2.LINE_AA,
            )

    def close(self) -> None:
        self.hands.close()


def detect_hands(frame) -> List[HandResult]:
    """One-shot helper kept for the required public function name."""
    tracker = HandTracker(max_num_hands=2)
    try:
        return tracker.detect_hands(frame)
    finally:
        tracker.close()
