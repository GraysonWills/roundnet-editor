# Hardware and installation

[Quick start](../README.md#quick-start) · [Review and export](USAGE.md) · [Model card](../MODEL_CARD.md)

## Choosing a computer

The editor selects **CUDA** if PyTorch can use it and **CPU** otherwise. A CUDA-capable NVIDIA GPU is recommended for processing full matches. You can test the editor on a CPU with a short clip first. There is no device switch in `condense.py`. This release does not select Apple Metal (MPS).

| Component | What matters |
| --- | --- |
| Processor and operating system | Use a 64-bit environment supported by your Python and PyTorch builds. FFmpeg decoding and video encoding use the CPU even during a CUDA run. |
| Memory | Both available RAM and the length of the recording matter. There is no validated minimum RAM or VRAM figure. The measurements below give scale for individual runs. |
| Disk | The release ZIP is 62.8 MiB, about 69 MiB extracted. Allow several additional GB for dependencies, plus space for the recording, both sets of video outputs, temporary files and caches. Use `--export video` or `--export clips` to save only one format. |
| Filesystem | Use a writable local disk that supports hard links for the output, such as NTFS or ext4. Use `--cache` to place analysis files on a different drive. |
| Browser | To review intervals, use a browser capable of playing the original file. H.264 video and AAC audio in MP4 are a good starting point. |

## Measurements on real footage

The original v17g benchmark below measured a combined movie only. Use `--export video` to request that workload in editor v17g.1. Exporting the individual clips adds processing time and disk usage.

### NVIDIA DGX Spark · Linux ARM64

One complete run used an NVIDIA GB10 with 121 GiB of unified memory visible to Linux, Python 3.12, PyTorch 2.13.0+cu130, torchvision 0.28.0+cu130, OpenCV 4.13.0 and FFmpeg 6.1.1. This was a test system. The editor does not require a DGX.

| Measurement | Observed on the Poznań recording |
| --- | --- |
| Input | 22 min 48 s, H.264, 640 × 360, 30 fps, AAC audio |
| First run with an empty cache | **4 min 55 s** from starting the command through MP4 export |
| Analysis | 249.19 s extracting signals and 3.94 s making edit decisions |
| Output | 63 intervals, 8 min 18.6 s, H.264 and AAC streams of equal duration |
| Files left on disk | About 58 MiB of analysis cache plus 39 MiB for the movie |
| Second run using the cache | **8.10 s** for `--review-only`. All 63 proposed intervals matched the first run. |

GNU time reported a maximum resident set size of about 2.61 GiB. PyTorch recorded a peak of about 1.22 GiB of allocated GPU tensors during the higher-resolution pose pass. These measurements cover different scopes. They exclude some system and driver overhead and cannot establish a minimum GPU size. Time and memory vary with hardware, footage, cache state and other workloads.

A separate export using `python -m roundnet.render` with the saved preview EDL produced the same 498.6-second stream durations and left another 158 MiB of segment cache. Allow space for these segments if you make corrections.

### Exporting both formats with v17g.1

With the existing analysis cache, v17g.1 took 2 min 14 s to export the same game in both formats on the DGX. The combined MP4 matched the original v17g movie byte for byte. The 63 individual clips took about 38 MiB of additional space. Each clip had audio and video durations matching its entry in `clips/index.csv`. This run reused previously extracted signals and is separate from the first-run timing above.

### Windows 11 · CPU only

A second test used an AMD Ryzen 5 5500 with 32 GiB of RAM, Windows 11, Python 3.12, PyTorch 2.16.0+cpu and torchvision 0.29.2+cpu. The editor used its default two PyTorch CPU threads. The sample was the first 30.03 seconds of the same 640 × 360 game.

| Measurement | Observed on the CPU sample |
| --- | --- |
| First pose and motion pass | 93.84 s |
| Higher-resolution pass | 384.04 s |
| Time spent on those two passes alone | **7 min 58 s** |
| Python process working set during the second pass | About 2.8 GiB at one observation, excluding FFmpeg |

The first Windows install picked up OpenCV 5.1, which failed in the next step when locating the ball. The two completed passes were cached. With OpenCV 4.14.0 installed, the editor reused them and completed the preview. It found too few contacts in this short sample and kept the entire recording, as expected for a fallback. A separate test of the manual export command with two chosen intervals produced a 13-second MP4 with matching audio and video durations.

The times above cover feature extraction only. They do not measure a complete CPU export.

Try a short sample before committing to a full match on CPU. Even for a short clip, processing can take much longer than playback.

## Installation checks

Start in the folder containing `condense.py`. The Git checkout uses `editor/`. The release ZIP already contains the runnable files at its top level. The automatic GitHub source archives use the checkout layout.

1. Install [Python](https://www.python.org/downloads/) 3.11 or 3.12 and [FFmpeg](https://ffmpeg.org/download.html) with ffprobe. Add the directory containing the video executables to PATH.
2. Create a virtual environment as shown in the [quick start](../README.md#quick-start). In PowerShell, use the following commands.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If local policy blocks activation, use Command Prompt as shown in the quick start, or substitute `.\.venv\Scripts\python.exe` for `python` in the following commands.

3. Check which Python and video tools are available in that terminal.

```sh
python --version
ffmpeg -version
ffprobe -version
ffmpeg -hide_banner -encoders
```

Look for `libx264` and `aac` in the encoders list. These matter at export time. The model check only checks whether the executables are discoverable.

4. Install a compatible PyTorch and torchvision pair. For NVIDIA GPU acceleration, use the [official PyTorch selector](https://pytorch.org/get-started/locally/) with the appropriate OS, Pip and a compatible CUDA build. Install the packages inside the active environment. For CPU use on Windows or Linux x86-64, run the command below.

```sh
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

5. Install the remaining dependencies and confirm the selected device.

```sh
python -m pip install -r requirements.txt
python -m pip check
python -c "import cv2; print(cv2.__version__)"
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__); print('CUDA available', torch.cuda.is_available())"
python condense.py --check
```

**Check that OpenCV prints a 4.x version.** OpenCV 5.1 changes the shape of the coordinates returned by `cv2.findNonZero`. The [ball tracker](../editor/scripts/cache_serve_ball.py) expects the 4.x format. Editor v17g.1 includes this constraint in the requirements and checks the installed major version before analysis. With the older v17g archive, add `"opencv-python>=4.8,<5"` to the requirements installation command.

The [requirements file](../editor/requirements.txt) specifies PyTorch 2.4 or newer, torchvision 0.19 or newer, NumPy 1.26 or newer, SciPy 1.12 or newer and Ultralytics 8.4.60. Use a matching pair of PyTorch packages. If you expected GPU acceleration but see `False`, check the active environment, driver and PyTorch build.

A successful check verifies 160 package files and loads the detector, editing models and pose encoder. This test does not decode your recording or export a movie. Follow it with a [short trial](USAGE.md#make-an-automatic-edit).

## Verify a download

The SHA-256 digest of the specific release asset **Roundnet-v17g.1.zip** is

```text
f146ac1aeeceb6ee7a8e9f45cb1e800664bb09674b79500c70c67350eccc5c27
```

From the download folder, use `Get-FileHash .\Roundnet-v17g.1.zip -Algorithm SHA256` in PowerShell or `sha256sum Roundnet-v17g.1.zip` on Linux. The separate GitHub-generated source archives have different contents and checksums.

From the root of a Git checkout, this optional command verifies both the checkout and the downloaded release, including every ZIP member. Replace the example path with the location of your download.

```sh
python verify.py "../Roundnet-v17g.1.zip"
```

To verify only the checkout, use `python verify.py`. This script uses the Python standard library and works before installing PyTorch.
