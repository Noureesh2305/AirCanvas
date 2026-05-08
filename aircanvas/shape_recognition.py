from __future__ import annotations

from typing import Optional

import cv2
import numpy as np


class ShapeRecognizer:
    MIN_AREA = 80

    def recognize(self, stroke_image: np.ndarray) -> Optional[str]:
        if stroke_image is None or stroke_image.size == 0:
            return None
        if stroke_image.ndim == 3:
            stroke_image = cv2.cvtColor(stroke_image, cv2.COLOR_BGR2GRAY)

        _, binary = cv2.threshold(stroke_image, 40, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(contour)
        if area < self.MIN_AREA:
            return None

        perimeter = cv2.arcLength(contour, True)
        if perimeter <= 0:
            return None

        epsilon = 0.04 * perimeter
        approx = cv2.approxPolyDP(contour, epsilon, True)
        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = w / float(h) if h else 0.0

        if len(approx) == 2 or min(w, h) < max(w, h) * 0.25:
            return "line"
        if len(approx) == 3:
            return "triangle"
        if len(approx) == 4:
            return "square" if 0.85 <= aspect_ratio <= 1.15 else "rectangle"

        circularity = 4 * np.pi * area / (perimeter * perimeter)
        if circularity > 0.62:
            return "circle"
        return None

