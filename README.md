# Roundnet Editor

Turn a continuous roundnet recording into **one condensed game and a folder of individual MP4 clips**. Choose where to save them. The editor looks for serves, retries, rallies and the reactions that follow a point. Use the local review page to restore a missed play or adjust a cut.

**Editor v17g.1 · Experimental v17g model** [Download the editor and weights (62.8 MiB)](https://github.com/GraysonWills/roundnet-editor/releases/download/v17g.1/Roundnet-v17g.1.zip) · [Release notes](https://github.com/GraysonWills/roundnet-editor/releases/tag/v17g.1) · [AGPL-3.0](LICENSE)

[Quick start](#quick-start) · [Export options](#export-options) · [Review and correct cuts](docs/USAGE.md#review-before-rendering) · [Hardware and benchmarks](docs/HARDWARE.md) · [Model and test results](MODEL_CARD.md)

## What it does

- Finds likely play using player movement, posture, ball motion and court sound. You supply the video. No point timestamps or score sheet are required.
- Keeps context before serves and can extend a rally ending when a player is still chasing, diving or reacting.
- Preserves the original recording and numbers the clips in source order. A CSV index lists the start and end of each clip on the original timeline.
- Runs locally after setup with all 25 weight files included. No account, API key or cloud upload is needed to process a game.

Start with **one uncut game, one court and a steady camera**. Clear court audio helps. A broadcast with multiple courts, replays or camera switches can confuse the editor. It can keep an entire game when uncertain. Always check the cut before publishing.

## What you need

| Component | Requirement |
| --- | --- |
| Computer | A 64-bit system with a compatible PyTorch build. CPU mode is available. An NVIDIA GPU with CUDA is recommended for full matches. |
| Python | Use Python 3.11 or 3.12 and a matching pair of PyTorch and torchvision packages. |
| OpenCV | The requirements file selects OpenCV 4.x. Version 5.1 changes the coordinate format used by the ball tracker. |
| Video tools | [FFmpeg and ffprobe](https://ffmpeg.org/download.html) on your PATH. FFmpeg needs libx264 and AAC encoding. |
| Storage | Local writable space for the recording, Python environment, cache, temporary files and output. The output folder needs hard-link support. |

See [hardware and setup](docs/HARDWARE.md) for tested machines, memory observations, processing times and installation checks. Minimum RAM and GPU memory have yet to be established.

## Quick start

### 1. Get the editor

Extract [Roundnet-v17g.1.zip](https://github.com/GraysonWills/roundnet-editor/releases/download/v17g.1/Roundnet-v17g.1.zip) and open a terminal in the folder containing `condense.py`. Keep the extracted folder intact.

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

Then run these commands for either setup.

```sh
python -m pip install -r requirements.txt
python condense.py --check
```

Look for `Verified 160 package files.` and a line saying the models loaded on `cuda` or `cpu`. This checks the installation without processing a video.

### 4. Edit your first game

Replace `match.mp4` with your original recording and `Exports/Game 1` with the destination you want. The editor creates missing folders.

```sh
python condense.py "match.mp4" --output-dir "Exports/Game 1"
```

```text
Exports/Game 1/
├── condensed.mp4
├── clips/
│   ├── clip-001.mp4
│   ├── clip-002.mp4
│   ├── …
│   └── index.csv
├── condensed.review.html
├── condensed.edl.json
└── condensed.serves.json
```

Watch **condensed.mp4** for the whole edit or open **clips/** for individual videos. Each clip follows one retained interval, which may include retries or several exchanges. Use [the CSV index](docs/USAGE.md#find-a-clip-in-the-original-game) to find a clip in the original recording.

## Export options

Run one command from the folder containing `condense.py`. Replace the quoted paths with your recording and [chosen destination](docs/USAGE.md#choose-a-destination-folder). Use a fresh folder for each new edit to avoid filename collisions.

| What you want | Command |
| --- | --- |
| Combined movie and clips (default) | `python condense.py "match.mp4" --output-dir "Exports/Game 1"` |
| Combined movie only | `python condense.py "match.mp4" --output-dir "Exports/Game 1" --export video` |
| Separate clips and CSV only | `python condense.py "match.mp4" --output-dir "Exports/Game 1" --export clips` |
| Review cuts before rendering | `python condense.py "match.mp4" --output-dir "Preview" --review-only` |

Every mode also saves the review page, edit decision list (EDL) and detector report. Open `condensed.review.html` to [adjust the cuts and export the corrected edit](docs/USAGE.md#review-before-rendering).

**Already have a movie and its EDL?** [Export just the missing clips](docs/USAGE.md#add-clips-to-an-existing-edit) without running detection again. If you use a movie name such as `short.mp4` instead of `--output-dir`, v17g.1 creates `short.clips/` beside it by default.

## How well does it work?

Across eight calibration games, v17g turned **2 h 59 min 58 s** of footage into **1 h 12 min 50 s** and kept all 438 marked serve windows and 280 marked rally endings. Those windows include stopped attempts and reactions. One game was kept in full.

**All eight games influenced the settings.** The results describe those games only. Earlier versions clipped reactions on a blind test. Independent testing of v17g on new games is still needed. [See the evaluation, training history and limitations](MODEL_CARD.md).

## Source, verification and license

This repository contains the inference code and trained weights. The original recordings, training datasets and full experiment history are excluded. Run `python verify.py` from the repository root to verify the packaged files. See [integrity checks](docs/HARDWARE.md#verify-a-download) for the ZIP.

Roundnet Editor is released under [GNU AGPL-3.0](LICENSE). It includes the Ultralytics YOLO26m pose model. See [third-party components and attribution](THIRD_PARTY.md).
