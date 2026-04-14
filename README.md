# Hand Palm Scanner → Video Player

Detects an open hand palm via webcam using MediaPipe. Hold your palm steady for **2 seconds** to automatically launch a video in fullscreen.

## Features

- Real-time hand tracking with futuristic scanning overlay
- Open palm detection (all 5 fingers extended)
- Fullscreen video playback via OpenCV
- Restart/quit controls

## Setup

```bash
pip install -r requirements.txt
```

Set your video path in `main.py`:

```python
VIDEO_PATH = " Just add video path in the main.py "
```

> Change `CAMERA_INDEX` (default `1`) to `0` or `2` if your webcam isn't detected.

## Run

```bash
python main.py
```

## Controls

| Key | Action                          |
| --- | ------------------------------- |
| `q` | Quit                            |
| `r` | Restart detection (after video) |

## Note

- macOS is used for screen resolution detection (`system_profiler`). On other OS, it falls back to 1440×900.
