from __future__ import annotations

import os
import re
from typing import List, Optional, Tuple

import cv2
import numpy as np

try:
    from tensorflow.keras import Sequential
    from tensorflow.keras.datasets import mnist
    from tensorflow.keras.layers import Conv2D, Dense, Flatten, MaxPooling2D
    from tensorflow.keras.models import load_model
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.utils import to_categorical
    TF_AVAILABLE = True
except ModuleNotFoundError:  # pragma: no cover
    TF_AVAILABLE = False


ModelType = object

VALID_EXPRESSION_PATTERN = re.compile(r"^[0-9+\-*/]+$")


class CalculatorEngine:
    MODEL_FILENAME = "digit_model.h5"
    DEFAULT_MODEL_SIZE = (28, 28)

    def __init__(self, model_dir: Optional[str] = None) -> None:
        self.expression = ""
        self.result = ""
        self.model_dir = model_dir or os.path.dirname(__file__)
        self.model_path = os.path.join(self.model_dir, self.MODEL_FILENAME)
        self.model = self.load_or_train_digit_model(self.model_path)

    def _ensure_tensorflow_available(self) -> None:
        if not TF_AVAILABLE:
            raise RuntimeError(
                "TensorFlow is required for calculator mode. "
                "Install dependencies from requirements.txt."
            )

    def _build_digit_model(self, input_shape: Tuple[int, int, int] = (28, 28, 1)) -> ModelType:
        self._ensure_tensorflow_available()
        model = Sequential(
            [
                Conv2D(32, kernel_size=(3, 3), activation="relu", input_shape=input_shape),
                MaxPooling2D(pool_size=(2, 2)),
                Conv2D(64, kernel_size=(3, 3), activation="relu"),
                MaxPooling2D(pool_size=(2, 2)),
                Flatten(),
                Dense(128, activation="relu"),
                Dense(10, activation="softmax"),
            ]
        )
        model.compile(optimizer=Adam(learning_rate=0.001), loss="categorical_crossentropy", metrics=["accuracy"])
        return model

    def load_or_train_digit_model(self, model_path: str) -> ModelType:
        self._ensure_tensorflow_available()
        if os.path.exists(model_path):
            return load_model(model_path)

        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        (x_train, y_train), (x_test, y_test) = mnist.load_data()
        x_train = x_train.astype("float32") / 255.0
        x_test = x_test.astype("float32") / 255.0
        x_train = np.expand_dims(x_train, -1)
        x_test = np.expand_dims(x_test, -1)
        y_train = to_categorical(y_train, 10)
        y_test = to_categorical(y_test, 10)

        model = self._build_digit_model(x_train.shape[1:])
        model.fit(x_train, y_train, batch_size=128, epochs=3, validation_data=(x_test, y_test), verbose=2)
        model.save(model_path)
        return model

    def _binary_stroke(self, image: np.ndarray) -> np.ndarray:
        if image.ndim == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        _, binary = cv2.threshold(image, 40, 255, cv2.THRESH_BINARY)
        if np.count_nonzero(binary) > binary.size * 0.55:
            binary = cv2.bitwise_not(binary)
        return binary

    def preprocess_digit(self, image: np.ndarray) -> np.ndarray:
        thresh = self._binary_stroke(image)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
            thresh = thresh[y : y + h, x : x + w]

        if thresh.size == 0:
            thresh = np.zeros(self.DEFAULT_MODEL_SIZE, dtype=np.uint8)

        h, w = thresh.shape
        scale = 20.0 / max(w, h) if max(w, h) > 0 else 1.0
        resized_width = max(1, int(w * scale))
        resized_height = max(1, int(h * scale))
        resized = cv2.resize(thresh, (resized_width, resized_height), interpolation=cv2.INTER_AREA)

        padded = np.zeros(self.DEFAULT_MODEL_SIZE, dtype=np.uint8)
        x_offset = (self.DEFAULT_MODEL_SIZE[0] - resized_width) // 2
        y_offset = (self.DEFAULT_MODEL_SIZE[1] - resized_height) // 2
        padded[y_offset:y_offset + resized_height, x_offset:x_offset + resized_width] = resized
        padded = cv2.GaussianBlur(padded, (3, 3), 0)
        return padded

    def predict_digit(self, image: np.ndarray) -> Optional[str]:
        self._ensure_tensorflow_available()
        processed = self.preprocess_digit(image)
        normalized = processed.astype("float32") / 255.0
        normalized = normalized.reshape(1, 28, 28, 1)

        prediction = self.model.predict(normalized, verbose=0)
        digit = int(np.argmax(prediction, axis=-1)[0])
        confidence = float(np.max(prediction))
        if confidence < 0.65:
            return None
        return str(digit)

    def detect_operator(self, image: np.ndarray) -> Optional[str]:
        thresh = self._binary_stroke(image)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=1)

        lines = cv2.HoughLinesP(
            thresh,
            rho=1,
            theta=np.pi / 180,
            threshold=10,
            minLineLength=max(10, min(thresh.shape) // 4),
            maxLineGap=10,
        )
        if lines is None:
            return None

        horizontal = 0
        vertical = 0
        diagonal = 0
        for x1, y1, x2, y2 in lines[:, 0]:
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
            if abs(angle) < 20:
                horizontal += 1
            elif abs(abs(angle) - 90) < 20:
                vertical += 1
            elif 20 < abs(angle) < 70:
                diagonal += 1

        if horizontal >= 1 and vertical >= 1:
            return "+"
        if horizontal >= 1 and vertical == 0 and diagonal == 0:
            return "-"
        if diagonal >= 2:
            return "*"
        if diagonal == 1 and horizontal == 0 and vertical == 0:
            return "/"
        return None

    def predict_character(self, image: np.ndarray) -> Optional[str]:
        operator = self.detect_operator(image)
        if operator is not None:
            return operator
        return self.predict_digit(image)

    def capture_expression(self, stroke_image: np.ndarray) -> Optional[str]:
        return self.predict_character(stroke_image)

    def append_character(self, character: str) -> None:
        if character:
            self.expression += character

    def reset(self) -> None:
        self.expression = ""
        self.result = ""

    def evaluate(self) -> Tuple[Optional[str], str]:
        result, status = self.evaluate_expression(self.expression)
        self.result = result if result is not None else status
        return result, status

    def evaluate_expression(self, expression: str) -> Tuple[Optional[str], str]:
        expression = expression.strip()
        if not expression:
            return None, "No expression"
        if not VALID_EXPRESSION_PATTERN.match(expression):
            return None, "Invalid expression"
        if expression[0] in "+-*/" or expression[-1] in "+-*/":
            return None, "Incomplete expression"
        try:
            result = eval(expression, {"__builtins__": None}, {})
        except ZeroDivisionError:
            return None, "Divide by zero"
        except Exception:
            return None, "Invalid expression"
        return str(result), "OK"
