# Facial Expression Detector

Shows your facial expression live from the webcam: happy, sad, angry, surprise, fear, disgust or neutral, with a score for each.

Built with Python, OpenCV and [DeepFace](https://github.com/serengil/deepface).

## Run it

```bash
pip install -r requirements.txt
python detector.py             # asks which camera to use
python detector.py --camera 0  # skips the question
```

The first run downloads a small model file. Press **Q** to quit.

## How it works

1. The main loop reads and draws video frames.
2. A second thread runs DeepFace on the newest frame only, up to about 6 times a second, so slow analysis doesn't freeze the video or fall behind it.
3. Scores are averaged over time. The label changes only when a new expression leads by 8 points for 4 readings in a row, which stops it flickering.

| File | What's in it |
|---|---|
| `detector.py` | Camera, face analysis and drawing |
| `emotion_state.py` | Background thread and label smoothing |
| `tests/` | Tests that need no camera or model: `pip install pytest && python -m pytest` |

## Limits

- The emotion model is DeepFace's pre-trained one. I didn't train it, and I haven't measured its accuracy.
- It follows one face, the largest in view.
- It reads facial expressions, not how someone actually feels. Don't use it to judge people.

## Troubleshooting

- **Camera won't open:** close other apps that use it, or try another number with `--camera`.
- **Slow:** raise `ANALYSIS_INTERVAL` in `detector.py`.
