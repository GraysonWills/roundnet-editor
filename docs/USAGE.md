# Export a condensed game and individual clips

[Start and install](../README.md) · [Hardware and setup](HARDWARE.md) · [How the model works](../MODEL_CARD.md)

These commands use [Roundnet Editor v17g.1](https://github.com/GraysonWills/roundnet-editor/releases/tag/v17g.1). If you have the original v17g release, install v17g.1 in a separate folder. You can [reuse existing edit lists](#add-clips-to-an-existing-edit).

Use one continuous game from a single court. For the first run, try a local H.264 MP4 with clear court audio, a stable camera and the net and players in view. Split a long tournament broadcast into games first. The editor reads the first video stream and uses audio when available. A missing or silent track can leave much more waiting in the cut.

Run the commands below in the folder containing `condense.py` with the Python environment active. Replace `match.mp4` with the path to your recording. Quotes protect spaces in file names.

## Make an automatic edit

Choose a destination with `--output-dir`. By default, the editor saves **both the condensed game and a folder of individual MP4 clips**. It creates the destination if needed and leaves your original recording intact.

```sh
python condense.py "match.mp4" --output-dir "Exports/Game 1"
```

| Inside `Exports/Game 1/` | What it contains |
| --- | --- |
| `condensed.mp4` | The entire edit in one movie, with the original sound when available. |
| `clips/clip-001.mp4`, `clips/clip-002.mp4`, … | One playable MP4 for each retained interval, numbered in source order. |
| `clips/index.csv` | Each clip’s filename (`clip`), `start_seconds`, `end_seconds` and `duration_seconds`. Times refer to the original recording. |
| `condensed.review.html` | A local page for inspecting and correcting the proposed cuts. |
| `condensed.edl.json` | The automatic edit decision list (EDL). Its `kept` intervals determine the cuts. |
| `condensed.serves.json` | Detector diagnostics. |

**One interval can include a retry or several exchanges.** The number of clips can differ from the number of points. If the editor keeps a whole game as a precaution, the clips folder contains one full-length clip.

## Choose a destination folder

A relative path such as `Exports/Game 1` starts in the terminal’s current folder. To save the files elsewhere, use a full path. Keep the quotes around paths with spaces.

**Windows PowerShell or Command Prompt**

```powershell
python condense.py "C:\Videos\Game 1.mp4" --output-dir "D:\Roundnet\Game 1"
```

**Linux with Bash**

```bash
python condense.py "$HOME/Videos/Game 1.mp4" --output-dir "$HOME/Exports/Game 1"
```

The editor leaves unrelated files alone and refuses to overwrite a requested movie, companion file or clips folder. **Let the editor create `clips/` itself.** Even an empty `clips/` folder blocks a clip export. For a second game, use a different destination such as `Exports/Game 2`. The `--cache` flag controls reusable analysis files separately from your exports.

## Find a clip in the original game

Open `clips/index.csv` in a spreadsheet. Here are the first three clips from the Poznań export.

```csv
clip,start_seconds,end_seconds,duration_seconds
clip-001.mp4,0.0,1.5,1.5
clip-002.mp4,54.2,57.1,2.9
clip-003.mp4,93.9,101.0,7.1
```

To find `clip-003.mp4`, jump to **1:33.9** in the original game. The clip ends at **1:41.0** and runs for 7.1 seconds. The condensed movie skips earlier gaps, so its playback clock differs from the original.

## Choose what to export

Both `condense.py` and `python -m roundnet.render` accept the same export options.

| Option | Video output |
| --- | --- |
| `--export both` (default) | Combined movie, individual clips and CSV index |
| `--export video` | Combined movie only |
| `--export clips` | Individual clips and CSV index only |

`condense.py` also writes the review page, EDL and diagnostics in every export mode. Choose one destination format per command. To name the movie yourself, pass an MP4 path and omit `--output-dir`.

```sh
python condense.py "match.mp4" "Exports/Final.mp4"
```

This creates `Exports/Final.mp4`, `Exports/Final.clips/` and three companion files that share the `Final` base name. Add `--export video` if you only want the combined movie and companion files.

### Add clips to an existing edit

If you exported just the movie, you can add clips later without running detection again. For example, these commands use the same folder and the same automatic edit.

```sh
python condense.py "match.mp4" --output-dir "Exports/Game 2" --export video
python -m roundnet.render "match.mp4" "Exports/Game 2/condensed.edl.json" --output-dir "Exports/Game 2" --export clips
```

The second command leaves `condensed.mp4` untouched. To match a manually corrected movie, use the corrected EDL instead.

For a movie named `short.mp4` from the original v17g release, use its `short.edl.json` file and the **original uncut game**. This creates `Exports/Game 1/clips/` and its CSV index.

```sh
python -m roundnet.render "match.mp4" "short.edl.json" --output-dir "Exports/Game 1" --export clips
```

### Add a movie to a clips-only export

Use the **original recording** and the EDL saved by the clips-only run. The following command creates `Exports/Game 1/condensed.mp4` and leaves the clips alone.

```sh
python -m roundnet.render "match.mp4" "Exports/Game 1/condensed.edl.json" --output-dir "Exports/Game 1" --export video
```

If you lost the EDL, run `condense.py` on the original recording in a fresh output folder to make a new edit.

## Review before rendering

Use `--review-only` with `condense.py` to write just the review page, EDL and diagnostics. Omit `--export` for this step.

```sh
python condense.py "match.mp4" --output-dir "Preview" --review-only
```

1. Open `Preview/condensed.review.html` in a browser on the same computer. If the preview is blank, use **Original recording** to select `match.mp4`.
2. Use **Play interval** to check each start and end. Scrub the original across the gaps, too. Look for missed retries, dives, the last touch and the players’ reaction to a call.
3. Change **Start** or **End** in source seconds. For example, if the cut ends at 84.2 and the reaction ends at 85.0, try 85.4 and replay the interval. Avoid overlapping the next interval.
4. To recover a whole missed point, seek to its start, choose **Add interval at playhead** and set its end. **Remove interval** drops an unwanted section. Keep at least one valid interval.
5. Enter a **Reviewer** name and click **Save corrected EDL**. The browser downloads `reviewed-edl.json`. Saving the file leaves the original proposal and any existing MP4 untouched.

Move the downloaded JSON into the working folder or use its full path. Export the corrected movie and clips from the original recording.

```sh
python -m roundnet.render "match.mp4" "reviewed-edl.json" --output-dir "Exports/Corrected"
```

If the proposed edit already looks good, render it directly instead.

```sh
python -m roundnet.render "match.mp4" "Preview/condensed.edl.json" --output-dir "Exports/Approved"
```

These commands use the saved intervals without running the detectors again. The renderer checks the original file’s SHA-256 fingerprint. A re-encoded copy will fail that check. Running `condense.py` again creates a new automatic proposal and ignores manual changes.

## Cache and privacy

To put reusable analysis files on a drive with more space, supply the same cache directory on later runs.

```sh
python condense.py "match.mp4" "second-cut.mp4" --cache "../game-cache"
```

The default analysis cache is `cache/` beside `condense.py`. The standalone renderer uses `.render-cache/` beside the output by default. Use its `--work` flag to change that location. You can remove these caches after all related commands finish. Later runs may need to recompute features or encode segments again.

**Keep working files private.** Caches can contain portions of the video. The review page embeds a local path to the original. A reviewed EDL includes the reviewer name. Inspect the movie and clips before sharing them.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Missing `ffmpeg` or `ffprobe` | Run both version commands in the same terminal as Python. Reopen the terminal after changing PATH. |
| `too many values to unpack` in `cache_serve_ball.py` | Run `python -m pip install "opencv-python>=4.8,<5"` in the same environment. Retry with the same cache so the completed pose passes can be reused. |
| Checksum mismatch | Re-extract the official archive into a clean folder or use a clean checkout. Keep the packaged files and line endings intact. |
| Output name or clips folder already used | Pick a fresh destination or MP4 name. If an EDL already exists, render only the missing outputs as shown above. |
| Empty or broken browser preview | Choose the original file manually. Try a browser that supports its codec. Keep the exact source file for rendering. |
| Full game kept or little time saved | Inspect the detected audio status, camera motion and interruptions. A full-source fallback is intentional when the evidence is weak. |
| CUDA out of memory | Close other GPU workloads or use a CPU build of PyTorch in a separate environment. The CLI has no batch-size or device switch. |
| File link or permission error | Use a writable local output directory on a filesystem that supports hard links, such as NTFS or ext4. |
| Input stream duration missing | Check the video with `ffprobe`. Start with a complete, locally stored MP4 with a reported video duration. |

For help with the exact command syntax, run `python condense.py --help` or `python -m roundnet.render --help`.
