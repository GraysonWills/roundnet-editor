# Roundnet Editor v17g.1

One command produces a condensed game and individual MP4 clips in a folder you choose. This update uses the same experimental v17g model and weights as the original release.

[Full guide](https://github.com/GraysonWills/roundnet-editor/blob/main/docs/USAGE.md) · [Hardware](https://github.com/GraysonWills/roundnet-editor/blob/main/docs/HARDWARE.md) · [Model card](https://github.com/GraysonWills/roundnet-editor/blob/main/MODEL_CARD.md)

## Setup

Keep the extracted folder intact. Use Python 3.11 or 3.12 in a virtual environment. Install a compatible [PyTorch and torchvision pair](https://pytorch.org/get-started/locally/) for your hardware. A CUDA GPU is recommended for full games. CPU mode can be slow. Put FFmpeg with libx264 and AAC, and ffprobe, on PATH. Use a writable output drive that supports hard links.

Run these commands in the folder containing `condense.py`.

```sh
python -m pip install -r requirements.txt
python condense.py --check
python condense.py "match.mp4" --output-dir "Exports/Game 1"
```

## What you get

- `condensed.mp4` contains the full edit with source audio when available.
- `clips/clip-001.mp4`, `clips/clip-002.mp4` and subsequent clips are numbered in recording order. Each contains one retained interval. An interval can include retries or several exchanges.
- `clips/index.csv` lists the clip names, original start and end times and durations in seconds.
- `condensed.review.html`, `condensed.edl.json` and `condensed.serves.json` contain the review page, final intervals and detector diagnostics.

Supply a fresh output directory or choose unused names. You can also give a movie name such as `"Final.mp4"` in place of `--output-dir "Exports/Game 1"`. This puts the separate clips in `Final.clips/` beside the movie.

Use `--export video` for just the combined MP4 or `--export clips` for separate clips and the index. Both modes include review files. Use `--cache PATH` to store analysis files elsewhere.

## Review and correct

To inspect the edit before rendering, run

```sh
python condense.py "match.mp4" --output-dir "Preview" --review-only
```

Open `Preview/condensed.review.html` in a browser. Keep the original video available. Check each serve, retry, rally ending and reaction. Adjust the intervals, enter a reviewer name and choose **Save corrected EDL**. To export the corrected movie and clips, use the path to the downloaded file.

```sh
python -m roundnet.render "match.mp4" "reviewed-edl.json" --output-dir "Exports/Corrected"
```

This command also accepts a previous automatic EDL and the same `--export` options. It uses the saved cuts without running detection again. Keep review pages, caches and reviewer names private.

## Limitations and license

Use one uncut game with a steady view of one court. Quiet sound, nearby courts and off-camera chases can hide action. A weak recording can produce a full-length movie and a single full-length clip. All eight games in the published evaluation contributed to calibration. Check any new game before sharing it.

Roundnet Editor is distributed under GNU AGPL-3.0. The included Ultralytics YOLO26m pose model uses the same license. See [license text](weights/Ultralytics-LICENSE.txt) and [third-party notices](https://github.com/GraysonWills/roundnet-editor/blob/main/THIRD_PARTY.md).
