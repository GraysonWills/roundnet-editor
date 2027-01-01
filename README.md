# Roundnet Editor

Turn a continuous recording of a roundnet game into a shorter MP4. The editor looks for serves, retries, rallies and the reactions that follow a point. It cuts waiting time and gives you a local review page where you can restore a missed play or adjust a cut.

**v17g · Experimental** [Download the editor and weights (62.8 MiB)](https://github.com/GraysonWills/roundnet-editor/releases/download/v17g/Roundnet-v17g.zip) · [Release notes](https://github.com/GraysonWills/roundnet-editor/releases/tag/v17g) · [AGPL-3.0](LICENSE)

[Hardware and benchmarks](docs/HARDWARE.md) · [Review and export guide](docs/USAGE.md) · [Model and test results](MODEL_CARD.md)

## What it does

- Finds likely play using player movement, posture, ball motion and court sound. You supply the video. No point timestamps or score sheet are required.
- Keeps context before serves and can extend a rally ending when a player is still chasing, diving or reacting.
- Preserves the original file and writes a condensed movie, a browser-based review page and two JSON files.
- Runs locally after setup with all 25 weight files included. No account, API key or cloud upload is needed to process a game.

Start with **one uncut game, one court and a steady camera**. Clear court audio helps. A broadcast with multiple courts, replays or camera switches can confuse the editor. It can keep an entire game when uncertain. Always check the cut before publishing.

## What you need

| Component | Requirement |
| --- | --- |
| Computer | A 64-bit system with a compatible PyTorch build. CPU mode is available. An NVIDIA GPU with CUDA is recommended for full matches. |
| Python | Use Python 3.11 or 3.12 and a matching pair of PyTorch and torchvision packages. |
| OpenCV | Install OpenCV 4.x using the command below. OpenCV 5.1 can pass the model check and then fail during ball tracking. |
| Video tools | [FFmpeg and ffprobe](https://ffmpeg.org/download.html) on your PATH. FFmpeg needs libx264 and AAC encoding. |
| Storage | Local writable space for the recording, Python environment, cache, temporary files and output. The output folder needs hard-link support. |

See [hardware and setup](docs/HARDWARE.md) for tested machines, memory observations, processing times and installation checks. Minimum RAM and GPU memory have yet to be established.

## Quick start

### 1. Get the editor

Extract [Roundnet-v17g.zip](https://github.com/GraysonWills/roundnet-editor/releases/download/v17g/Roundnet-v17g.zip) and open a terminal in the folder containing `condense.py`. Keep the extracted folder intact.

If you prefer Git, clone the repository and enter the **editor** subfolder.

```sh
git clone https://github.com/GraysonWills/roundnet-editor.git
cd roundnet-editor/editor
```

### 2. Create a Python environment

**Windows Command Prompt**

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
```

**Linux with Bash**

```sh
python3.12 -m venv .venv
source .venv/bin/activate
```

Python 3.11 also works with the corresponding interpreter command. For PowerShell and other setup details, see the [installation guide](docs/HARDWARE.md).

### 3. Install and check

For an **NVIDIA GPU**, use the [PyTorch installation selector](https://pytorch.org/get-started/locally/) to install `torch` and `torchvision` for your operating system and CUDA setup in the active environment. For **CPU only** on Windows or Linux x86-64, use the following command.

```sh
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Then run these commands for either setup. **Include the OpenCV version constraint**, even if you are following the older instructions inside the ZIP.

```sh
python -m pip install -r requirements.txt "opencv-python>=4.8,<5"
python -c "import cv2; print(cv2.__version__)"
python condense.py --check
```

Look for an OpenCV version starting with `4.`, `Verified 159 package files.` and a line saying the models loaded on `cuda` or `cpu`. This checks the installation without processing a video.

### 4. Edit your first game

Replace `match.mp4` with your original video path. Choose an unused output name.

```sh
python condense.py "match.mp4" "short.mp4"
```

Watch **short.mp4** and open **short.review.html** to check the cuts against your original game. **short.edl.json** lists the final intervals in source seconds. **short.serves.json** contains detector diagnostics.

To check every interval before spending time on export, use a fresh name and the preview option.

```sh
python condense.py "match.mp4" "preview.mp4" --review-only
```

Open **preview.review.html**, make any corrections and choose **Save corrected EDL**. [Follow the review guide](docs/USAGE.md#review-before-rendering) to export your corrected MP4 without running detection again.

## How well does it work?

Across eight calibration games, v17g turned **2 h 59 min 58 s** of footage into **1 h 12 min 50 s** and kept all 438 marked serve windows and 280 marked rally endings. Those windows include stopped attempts and reactions. One game was kept in full.

**All eight games influenced the settings.** The results describe those games only. Earlier versions clipped reactions on a blind test. Independent testing of v17g on new games is still needed. [See the evaluation, training history and limitations](MODEL_CARD.md).

## Source, verification and license

This repository contains the inference code and trained weights. The original recordings, training datasets and full experiment history are excluded. Run `python verify.py` from the repository root to verify the packaged files. See [integrity checks](docs/HARDWARE.md#verify-a-download) for the ZIP.

Roundnet Editor v17g is released under [GNU AGPL-3.0](LICENSE). It includes the Ultralytics YOLO26m pose model. See [third-party components and attribution](THIRD_PARTY.md).
