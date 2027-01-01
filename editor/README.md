# Roundnet editor v17g

Additional reaction safeguards were calibrated with synthetic timing shifts.

Experimental recovery fit following the failed v17x test. All eight games informed calibration. No independent test remains. The extra reaction rules may cancel a trim or retain up to 3.6 seconds beyond v16s. Inspect every game before use.

This experimental editor first runs the frozen v16s baseline. It can
shorten quiet tails and restore extra time for long rallies or chases.
All clip starts are preserved. Silent and weak-signal recovery paths can
only gain time. The tail_edit field lists affected clips numbered from
zero. Positive ticks remove time and negative ticks add it. A tick is
0.1 seconds. Inspect the transitions before publishing any match.

The extra response layer can cancel cuts or retain late reactions.
When the final cut would strand at most six seconds, it keeps the
remaining source through the end. The tail_edit.closure record lists
those extra seconds separately because the source can end between ticks.

This experimental editor takes an uncut match with court sound. Keep the
extracted folder intact. No internet connection is required after setup.

Use Python 3.11 or 3.12. Install PyTorch and torchvision for your hardware.
Put FFmpeg with libx264 and AAC, and ffprobe, on PATH. A CUDA GPU is recommended.

Run the following commands in the extracted folder.

    python -m pip install -r requirements.txt
    python condense.py --check
    python condense.py match.mp4 condensed.mp4

Choose a new MP4 name. The editor saves the movie, edit decisions on the
source clock (.edl.json), the parent detector report (.serves.json) and a
local .review.html page. The detector report is diagnostic. The EDL is
the final list of retained intervals. Keep the input in place for review.
Add --review-only to skip the movie, or --cache PATH to reuse evidence.

The editor first runs v14, preserving its sound, pacing and splice checks.
For weak combined signals only, a second screen requires agreement
between separate visual and retry scores before it may trim the input.
On eligible matches it evaluates additional learned temporal weights at 10 Hz.
A suspected delivery may restore missing footage. Only supported boundaries
can move inward. The posture checks protect recent falls. There are no
match-specific instructions, review files or target durations in this package.

If the audio is missing or silent, the editor keeps every existing
visual fallback interval and can add suspected play. Some weak
recordings may be left entirely intact.

Inspect important plays before publishing. A spectator can trigger a false
positive. Quiet play, picture freezes, overlays, off-camera action and an
unexpected switch of court can hide a delivery or ending. Complete coverage
on other games cannot guarantee coverage on a new recording.

See weights/Ultralytics-LICENSE.txt for the pose encoder license.
