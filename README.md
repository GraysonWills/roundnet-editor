# Roundnet Editor

**v17g · Experimental** &nbsp; [Download the editor and weights](https://github.com/GraysonWills/roundnet-editor/releases/tag/v17g) · [Model card](MODEL_CARD.md) · [Runtime notes](editor/README.md)

Turn one uncut roundnet game into a condensed MP4. The editor uses video, court sound and player movement to preserve serves, retries, rally endings and reactions. It also produces a local review page and an edit list on the original game clock.

## Run a game

Use Python 3.11 or 3.12 and FFmpeg with `ffprobe`, libx264 and AAC. A CUDA GPU is recommended. Use the folder containing `condense.py`. In a Git checkout this is `editor/`. The release ZIP opens directly into that folder.

Create and activate a Python environment, then install PyTorch and torchvision appropriate for your hardware. Run these commands from the editor folder.

```bash
python -m pip install -r requirements.txt
python condense.py --check
python condense.py "match.mp4" "short.mp4"
```

The output path must be new. The editor leaves the original recording intact and writes four files.

| Output | Purpose |
| --- | --- |
| `short.mp4` | Condensed video with the source sound |
| `short.review.html` | Local playback for inspecting transitions |
| `short.edl.json` | Final kept intervals in source seconds |
| `short.serves.json` | Detector diagnostics |

Add `--review-only` to skip the video render. Keep the original game available for review, and choose a different output name for the eventual render. Use `--cache PATH` to specify a reusable evidence directory. Inference can run offline after setup.

## What to check before using an edit

Inspect stopped attempts, delayed reactions, dives, obscured plays and the last point. If the evidence is weak the editor may keep a complete game. V17g kept all marked windows on eight games **after calibration on those games**. It still needs independent testing.

The [v17g release](https://github.com/GraysonWills/roundnet-editor/releases/tag/v17g) contains the original frozen archive. The checkout contains the same 159 files plus their manifest under `editor/`. To verify the checkout without loading any models, run `python verify.py` from the repository root. To also verify a downloaded release, run `python verify.py path/to/Roundnet-v17g.zip`.

## Scope

This is an inference snapshot. It contains the runtime and weights, including the frozen parent stages. The original tournament footage, training datasets, local review outputs, caches and development history are excluded. The bundled pose model includes its [Ultralytics license](editor/weights/Ultralytics-LICENSE.txt).
