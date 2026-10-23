# Face Identifier

## Summary

Face Identifier uses your webcam to detect a face in real time and recognize its facial expression (happy, sad, angry, surprised, fearful, disgusted or neutral), displaying a matching emoji on screen. The long-term goal is to go beyond emojis and react to detected expressions with memes.

## Description

The app captures video from the webcam with OpenCV, detects faces using a Haar Cascade classifier, and classifies the dominant facial expression with a lightweight ONNX model (`emotion-ferplus`) run through OpenCV's DNN module — no TensorFlow/PyTorch required. The recognized expression is shown as a label over the face and as a hand-drawn emoji (no external emoji fonts/images needed) in the corner of the screen.

### Current features

- Real-time face detection via webcam
- Facial expression recognition (7 classes: anger, disgust, fear, happiness, sadness, surprise, neutral)
- On-screen emoji matching the detected expression, drawn procedurally with OpenCV primitives
- Lightweight, fully local/offline inference — no cloud API calls

### Roadmap

- [ ] Swap/extend the emoji overlay with meme images matched to each detected expression
- [ ] Overlay the reaction (emoji/meme) directly on top of the detected face instead of a fixed screen corner
- [ ] Support multiple faces at once, each with its own reaction
- [ ] Simple way to customize which meme/image maps to each expression

## Tech stack

- Python
- OpenCV (face detection + DNN inference)
- ONNX (`emotion-ferplus` model) for expression classification

## Project structure

- `main.py` — webcam capture loop, face detection, and on-screen overlay
- `emotion_model.py` — loads the ONNX model and predicts the dominant expression for a detected face
- `emoji_draw.py` — procedurally draws the emoji for each expression
- `modelos/` — ONNX model weights
- `requirements.txt` — Python dependencies

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python main.py
```

Press `q` with the webcam window focused to quit.
