# AirCanvas AI

AirCanvas AI is a gesture-based intelligent interaction platform built on webcam hand tracking. It keeps the original air drawing demo, then extends it into a multi-hand interaction system with drawing, gesture UI controls, calculator input, digit recognition, and shape recognition.

## Final Feature Stack

- Multi-hand support with MediaPipe Hands.
- Right hand only handles drawing.
- Left hand only handles controls.
- Stable gesture engine with hold persistence and cooldown timers.
- Explicit mode system:
  - `DRAW`
  - `CALCULATOR`
- Dynamic brush sizing with pinch.
- Color palette controlled by left-hand gestures.
- Eraser tool.
- Save system.
- Calculator mode with separated stroke capture, preprocessing, CNN digit prediction, expression building, and explicit evaluation.
- Basic shape recognition for line, triangle, rectangle, square, and circle.
- UI overlays for mode, tool, color, brush size, FPS, gesture hold progress, expression, result, and messages.

## Gesture Controls

Right hand is the drawing hand:

```text
One finger       -> Draw
Two fingers      -> Erase in DRAW mode
Fist             -> Pause drawing and finish the current stroke
```

Left hand is the control hand:

```text
Three fingers    -> Open color palette
Pinch            -> Change brush size dynamically
Thumbs up        -> Save drawing
Open palm        -> Clear screen in DRAW mode
Open palm        -> Evaluate expression in CALCULATOR mode
Four fingers     -> Switch to CALCULATOR mode
Two fingers      -> Switch to DRAW mode
```

Gestures must be held for several frames before activation, and discrete actions use cooldown timers so they do not repeatedly fire while the hand remains in the same pose.

## Calculator Flow

Calculator mode does not continuously read the screen. It follows a controlled interaction pipeline:

1. User switches to `CALCULATOR` mode with the left hand.
2. User writes one character in the air with the right hand.
3. User makes a right-hand fist to finish that stroke.
4. The stroke is captured separately.
5. The stroke is preprocessed into a normalized 28x28 image.
6. Operators are detected geometrically; digits are predicted by the CNN.
7. The predicted character is appended to the expression.
8. User holds the left open palm to evaluate.
9. Result appears in the overlay.

## Keyboard Shortcuts

```text
q -> Quit
s -> Save drawing
c -> Clear canvas and calculator state
e -> Eraser
- -> Decrease brush size
= -> Increase brush size
d -> DRAW mode
m -> CALCULATOR mode
```

## Project Structure

```text
aircanvas/
├── app_state.py
├── main.py
├── hand_tracker.py
├── gesture_controller.py
├── drawing_engine.py
├── calculator_engine.py
├── shape_recognition.py
├── ui_overlay.py
├── models/
├── saved_drawings/
└── requirements.txt
```

## Environment Setup

```bash
python -m venv aircanvas_env
aircanvas_env\Scripts\activate
cd aircanvas
pip install -r requirements.txt
```

## Run

```bash
python main.py
```

If the default webcam index does not work:

```bash
python main.py 1
```

## Demo Focus

Do not keep adding random features after this version. The goal is a stable, smooth, cleanly architected demo that presents AirCanvas as a polished gesture-based intelligent interaction platform.

