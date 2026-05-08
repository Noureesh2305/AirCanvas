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

MODEL_FILENAME = "digit_model.h5"
MODEL_PATH = os.path.join(os.path.dirname(__file__), MODEL_FILENAME)

VALID_EXPRESSION_PATTERN = re.compile(r"^[0-9+\-*/\s]+$")


def _ensure_tensorflow_available() -> None:
    if not TF_AVAILABLE:
        raise RuntimeError(
            "TensorFlow is required for digit recognition. "
            "Install the package with `pip install -r requirements.txt`."
        )


def capture_canvas(canvas: np.ndarray) -> np.ndarray:
    """Capture the current drawing canvas as a binary mask."""
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 40, 255, cv2.THRESH_BINARY)
    return mask


def preprocess_image(image: np.ndarray, size: Tuple[int, int] = (28, 28)) -> np.ndarray:
    """Convert a character image to a normalized 28x28 grayscale array."""
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    _, thresh = cv2.threshold(image, 40, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
        thresh = thresh[y:y + h, x:x + w]

    if thresh.size == 0:
        thresh = np.zeros(size, dtype=np.uint8)

    h, w = thresh.shape
    scale = 20.0 / max(w, h) if max(w, h) > 0 else 1.0
    resized_width = max(1, int(w * scale))
    resized_height = max(1, int(h * scale))
    resized = cv2.resize(thresh, (resized_width, resized_height), interpolation=cv2.INTER_AREA)

    padded = np.zeros(size, dtype=np.uint8)
    x_offset = (size[0] - resized_width) // 2
    y_offset = (size[1] - resized_height) // 2
    padded[y_offset:y_offset + resized_height, x_offset:x_offset + resized_width] = resized

    padded = cv2.GaussianBlur(padded, (3, 3), 0)
    return padded


def _build_digit_model(input_shape: Tuple[int, int, int] = (28, 28, 1)) -> ModelType:
    _ensure_tensorflow_available()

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


def train_digit_model(model_path: Optional[str] = None) -> ModelType:
    _ensure_tensorflow_available()

    model_path = model_path or MODEL_PATH
    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    x_train = np.expand_dims(x_train, -1)
    x_test = np.expand_dims(x_test, -1)

    y_train = to_categorical(y_train, 10)
    y_test = to_categorical(y_test, 10)

    model = _build_digit_model(x_train.shape[1:])
    model.fit(x_train, y_train, batch_size=128, epochs=3, validation_data=(x_test, y_test), verbose=2)
    model.save(model_path)
    return model


def load_or_train_digit_model(model_path: Optional[str] = None) -> ModelType:
    _ensure_tensorflow_available()
    model_path = model_path or MODEL_PATH
    if os.path.exists(model_path):
        return load_model(model_path)
    return train_digit_model(model_path)


def predict_digit(image: np.ndarray, model: ModelType) -> Optional[str]:
    """Predict a single digit from a preprocessed 28x28 image."""
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    processed = preprocess_image(image)
    normalized = processed.astype("float32") / 255.0
    normalized = normalized.reshape(1, 28, 28, 1)

    prediction = model.predict(normalized, verbose=0)
    digit = int(np.argmax(prediction, axis=-1)[0])
    confidence = float(np.max(prediction))
    if confidence < 0.65:
        return None
    return str(digit)


def detect_operator(image: np.ndarray) -> Optional[str]:
    """Detect a single operator symbol from a character image."""
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    _, thresh = cv2.threshold(image, 40, 255, cv2.THRESH_BINARY_INV)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=1)

    lines = cv2.HoughLinesP(
        thresh,
        rho=1,
        theta=np.pi / 180,
        threshold=10,
        minLineLength=max(3, min(thresh.shape) // 3),
        maxLineGap=8,
    )
    if lines is None:
        return None

    angles = []
    for x1, y1, x2, y2 in lines[:, 0]:
        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        if angle < -90:
            angle += 180
        if angle > 90:
            angle -= 180
        angles.append(angle)

    horizontal = sum(1 for angle in angles if abs(angle) <= 20)
    vertical = sum(1 for angle in angles if abs(abs(angle) - 90) <= 20)
    diagonal = sum(1 for angle in angles if 25 <= abs(angle) <= 65)

    if horizontal >= 1 and vertical >= 1:
        return "+"
    if horizontal >= 1 and vertical == 0 and diagonal == 0:
        return "-"
    if diagonal >= 2:
        return "*"
    if diagonal == 1 and horizontal == 0 and vertical == 0:
        return "/"
    return None


def segment_characters(canvas: np.ndarray) -> List[Tuple[int, np.ndarray]]:
    """Return sorted character segments from the current canvas."""
    mask = capture_canvas(canvas)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    cleaned = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    segments: List[Tuple[int, np.ndarray]] = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w * h < 400:
            continue
        segment = cleaned[y : y + h, x : x + w]
        segment = preprocess_image(segment)
        segments.append((x, segment))

    segments.sort(key=lambda item: item[0])
    return segments


def build_expression(chars: List[str]) -> str:
    """Construct a cleaned expression string from a list of characters."""
    cleaned = [c for c in chars if c and c in "0123456789+-*/"]
    return "".join(cleaned)


def evaluate_expression(expr: str) -> Tuple[Optional[str], str]:
    """Safely evaluate a numeric expression and return a result string."""
    expr = expr.strip()
    if not expr:
        return None, "No expression detected"
    if not VALID_EXPRESSION_PATTERN.match(expr):
        return None, "Invalid characters"
    if expr[0] in "+-*/" or expr[-1] in "+-*/":
        return None, "Incomplete expression"

    try:
        result = eval(expr, {"__builtins__": None}, {})
    except ZeroDivisionError:
        return None, "Divide by zero"
    except Exception:
        return None, "Invalid expression"

    return str(result), "OK"


def evaluate_canvas_expression(canvas: np.ndarray, model: ModelType) -> Tuple[str, str]:
    """Capture the canvas, recognize characters, and evaluate the expression."""
    segments = segment_characters(canvas)
    if not segments:
        return "", "No symbols found"

    symbols: List[str] = []
    for _, segment in segments:
        operator = detect_operator(segment)
        if operator is not None:
            symbols.append(operator)
            continue
        digit = predict_digit(segment, model)
        if digit is not None:
            symbols.append(digit)
            continue
        symbols.append("?")

    expression = build_expression(symbols)
    result, status = evaluate_expression(expression)
    if result is None:
        return expression, status
    return expression, result
