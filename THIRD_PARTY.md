# License and third-party components

Roundnet Editor, including the project code and the project’s model weights, is released under the [GNU Affero General Public License, version 3](LICENSE) (AGPL-3.0). The same terms apply to the v17g and v17g.1 release archives. The editor is provided without warranty as described in the license.

## Ultralytics pose model

The editor includes the unmodified [Ultralytics YOLO26m pose checkpoint](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26m-pose.pt) in [editor/weights](editor/weights). Ultralytics provides this model under AGPL-3.0. Its [license text](editor/weights/Ultralytics-LICENSE.txt) is included in the checkout and in the release archive.

- [Ultralytics source and training code for version 8.4.60](https://github.com/ultralytics/ultralytics/tree/v8.4.60)
- [Pose model documentation](https://docs.ultralytics.com/tasks/pose/) and [Ultralytics licensing](https://www.ultralytics.com/license)
- SHA-256 of `yolo26m-pose.pt` is `2fbf16367022256a226035695c5c389384c6706e8bb8ab8fcd0e7976f05443c4`.

## Separately installed dependencies

See [requirements.txt](editor/requirements.txt) for the Python packages. The runtime also calls the local FFmpeg and ffprobe executables. These packages and executables are installed separately and carry their own licenses. See [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE), [torchvision](https://github.com/pytorch/vision/blob/main/LICENSE), [NumPy](https://github.com/numpy/numpy/blob/main/LICENSE.txt), [SciPy](https://github.com/scipy/scipy/blob/main/LICENSE.txt) and [FFmpeg](https://ffmpeg.org/legal.html).

## Recordings and data

No match recordings or training datasets are distributed with this release. Some checkpoint metadata identifies historical source groups and training splits. The license on this project grants no rights to tournament broadcasts, player likenesses or recordings you process. Use recordings you have permission to edit and share.
