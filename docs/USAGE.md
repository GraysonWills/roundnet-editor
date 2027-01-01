# From an uncut game to a reviewed MP4

[Start and install](../README.md) · [Hardware and setup](HARDWARE.md) · [How the model works](../MODEL_CARD.md)

Use one continuous game from a single court. For the first run, try a local H.264 MP4 with clear court audio, a stable camera and the net and players in view. Split a long tournament broadcast into games first. The editor reads the first video stream and uses audio when available. A missing or silent track can leave much more waiting in the cut.

Run the commands below in the folder containing `condense.py` with the Python environment active. Replace `match.mp4` with the path to your recording. Quotes protect spaces in file names.

## Make an automatic edit

```sh
python condense.py "match.mp4" "short.mp4"
```

The recording stays intact. The editor verifies its files, extracts signals from the game, chooses intervals and renders the movie. The first run on a new source can take a while. The terminal reports how many seconds and clips were kept. The line comparing the result to v16s describes just the adjustments at the ends of clips.

| File | What to do with it |
| --- | --- |
| `short.mp4` | Watch the condensed game. The output keeps the source sound when available. |
| `short.review.html` | Open locally in a browser to inspect cuts against the original and correct them. |
| `short.edl.json` | Read or render the automatic edit decision list (EDL). The `kept` intervals use seconds on the original recording. |
| `short.serves.json` | Inspect detector diagnostics. The EDL contains the final cuts. |

**Use a new output name each time.** A previously generated MP4 or any of its three companion files will stop another run with that name. This applies even after a preview or a failed render.

## Review before rendering

Use this path to skip the initial movie export. A fresh MP4 name is still required. The generated files use the same base name.

```sh
python condense.py "match.mp4" "preview.mp4" --review-only
```

1. Open `preview.review.html` in a browser on the same computer. If the preview is blank, use **Original recording** to select `match.mp4`.
2. Use **Play interval** to check each start and end. Scrub the original across the gaps, too. Look for missed retries, dives, the last touch and the players’ reaction to a call.
3. Change **Start** or **End** in source seconds. For example, if the cut ends at 84.2 and the reaction ends at 85.0, try 85.4 and replay the interval. Avoid overlapping the next interval.
4. To recover a whole missed point, seek to its start, choose **Add interval at playhead** and set its end. **Remove interval** drops an unwanted section. Keep at least one valid interval.
5. Enter a **Reviewer** name and click **Save corrected EDL**. The browser downloads `reviewed-edl.json`. Saving the file leaves the original proposal and any existing MP4 untouched.

Move the downloaded JSON into the working folder or use its full path. Render the corrected version with the exact original video and a new movie name.

```sh
python -m roundnet.render "match.mp4" "reviewed-edl.json" "corrected.mp4"
```

If the proposed edit already looks good, render it directly instead.

```sh
python -m roundnet.render "match.mp4" "preview.edl.json" "approved.mp4"
```

These commands use the saved intervals without running the detectors again. The renderer checks the original file’s SHA-256 fingerprint. A re-encoded copy will fail that check. Running `condense.py` again creates a new automatic proposal and ignores manual changes.

## Cache and privacy

To put reusable analysis files on a drive with more space, supply the same cache directory on later runs.

```sh
python condense.py "match.mp4" "second-cut.mp4" --cache "../game-cache"
```

The default analysis cache is `cache/` beside `condense.py`. The standalone renderer uses `.render-cache/` beside the output by default. Use its `--work` flag to change that location. You can remove these caches after all related commands finish. Later runs may need to recompute features or encode segments again.

**Keep working files private.** Caches can contain portions of the video. The review page embeds a local path to the original. A reviewed EDL includes the reviewer name. Inspect the final MP4 before sharing it.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Missing `ffmpeg` or `ffprobe` | Run both version commands in the same terminal as Python. Reopen the terminal after changing PATH. |
| `too many values to unpack` in `cache_serve_ball.py` | Run `python -m pip install "opencv-python>=4.8,<5"` in the same environment. Retry with the same cache so the completed pose passes can be reused. |
| Checksum mismatch | Re-extract the official archive into a clean folder or use a clean checkout. Keep the packaged files and line endings intact. |
| Output name already used | Pick a fresh base name for all four files. If an EDL already exists, you can render it directly as shown above. |
| Empty or broken browser preview | Choose the original file manually. Try a browser that supports its codec. Keep the exact source file for rendering. |
| Full game kept or little time saved | Inspect the detected audio status, camera motion and interruptions. A full-source fallback is intentional when the evidence is weak. |
| CUDA out of memory | Close other GPU workloads or use a CPU build of PyTorch in a separate environment. The CLI has no batch-size or device switch. |
| File link or permission error | Use a writable local output directory on a filesystem that supports hard links, such as NTFS or ext4. |
| Input stream duration missing | Check the video with `ffprobe`. Start with a complete, locally stored MP4 with a reported video duration. |

For help with the exact command syntax, run `python condense.py --help` or `python -m roundnet.render --help`.
