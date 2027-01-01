# Roundnet Editor v17g

[Get started](README.md) · [Hardware](docs/HARDWARE.md) · [Review an edit](docs/USAGE.md)

**Experimental release.** The goal is to shorten a game while keeping every serve, retry, rally ending and visible reaction. The comparison baseline is v16s. Review the proposed cuts before publishing a match.

## How it makes a cut

1. **Extract signals.** FFmpeg decodes the original game. A frozen [YOLO26m pose model](THIRD_PARTY.md) locates people and their keypoints. The editor also measures motion, possible ball movement and changes in court sound.
2. **Find play.** The earlier detectors propose sections to keep, including possible retries and stopped attempts. The v16s stage sets the start of each clip.
3. **Adjust the ending.** Four additional timing networks estimate ongoing play, contact and ending activity at ten observations per second. The editor uses these estimates and player posture to decide whether to cut waiting time or protect a chase or delayed reaction.
4. **Apply safeguards.** Disagreement between timing estimates can limit a trim. The reaction rules can cancel a trim or hold up to 3.6 extra seconds beyond the baseline. A separate rule can keep a final fragment of up to six seconds. When the evidence is weak, the system may retain the whole game.

The editor runs from the local recording alone. It does not need a game ID, scoreboard, tournament schedule or pre-marked points. It produces an edit decision list (EDL) on the original timeline. It does not determine who won a point or generate a box score.

### Training and weight changes

The pose model stayed frozen. The smaller editing networks learned from features extracted from recorded games and labels for play and downtime. All 21 checkpoint files from v16s are unchanged in v17g. The four added networks, two audiovisual and two motion-only, learned timing cues from 96 earlier games in six groups.

We compared proposed intervals with independently reviewed timestamps and adjusted the weights and thresholds that control clip endings. The final reaction safeguards were calibrated on eight further games, including tests with small timing shifts. Running the editor on your file does not train it or update the weights.

This is an inference release. It includes the runtime, model files, settings and some historical split identifiers. It excludes source footage, feature caches, training datasets and the full research workflow.

[Model settings](editor/docs/results/serve-readout/tail.json) · [Inference code](editor/roundnet/serve_tail_runtime.py) · [Reaction rules](editor/roundnet/serve_tail_response.py)

### Reading an adjustment

The EDL’s `kept` list gives the final start and end in seconds. The `tail_edit.changes` entries explain changes relative to v16s. Clip indices start at zero. One tick is 0.1 seconds. Positive ticks shorten a clip and negative ticks extend it. The optional `tail_edit.closure` records extra time kept at the very end of the recording.

| Example from calibration | Start | v16s end | v17g end | Effect |
| --- | ---: | ---: | ---: | --- |
| Baltimore Blue, fifth rally ending | 236.0 s | 244.0 s | 242.5 s | Removed 1.5 s of waiting |
| USA–Germany, first rally ending | 14.6 s | 21.2 s | 23.0 s | Restored 1.49 s of marked action and reaction within a 1.8 s extension |

## Evaluation

Eight previously unused game intervals came from seven broadcasts. Only one entire broadcast was new to the project. Some players, courts and camera setups appeared in earlier material. AI reviewers marked the available serve windows, stopped attempts, terminal exchanges and reactions separately from the automatic editor.

A serve window includes up to 1.25 seconds of available lead-in and at least 0.75 seconds after contact where available. A stopped attempt includes the response and 0.4 seconds afterward. Each rally ending runs from the final delivery through 0.4 seconds after the last visible action. We check every required interval against the available source, so a clipped reaction counts as a miss even when the last hit is visible.

| Metric across eight recordings | Frozen v16s | Calibrated v17g |
| --- | ---: | ---: |
| Complete serve windows | 430 / 438 | 438 / 438 |
| Complete rally endings | 245 / 280 | 280 / 280 |
| Marked footage missing | 50.832 s | 0 s |
| Remaining verified post-rally wait | 358.27 s | 325.32 s |
| Total playback | 1:12:27 | 1:12:50 |

V17g removed **32.95 seconds of additional post-rally waiting**. Restoring reactions and other context made playback **23.04 seconds longer** overall. Figures use the available source duration. Independent review timestamps were used for scoring and calibration. The separate edits that directly use those timestamps to choose cuts are excluded here.

### Results by game

Durations are rounded to the nearest second. Each count is the number of complete marked windows retained by v17g.

| Game | Original | Automatic edit | Serve windows | Rally endings |
| --- | ---: | ---: | ---: | ---: |
| Baltimore Blue | 28:40 | 9:06 | 67 | 45 |
| Poznań | 22:48 | 8:19 | 55 | 30 |
| Richmond | 22:00 | 7:48 | 61 | 38 |
| Baltimore Red | 26:35 | 9:25 | 66 | 45 |
| Sunday Squads | 22:50 | 7:21 | 55 | 34 |
| Szczecin | 18:30 | 6:01 | 42 | 27 |
| USA–Germany | 22:05 | 8:21 | 59 | 37 |
| West Pomerania | 16:30 | 16:30 | 33 | 24 |

**All eight games influenced calibration.** Earlier candidates v17s and v17x clipped reactions on the final blind test pair. V17g was subsequently adjusted using those misses. The eight-game result measures replay performance. We have yet to establish how often v17g misses a serve or ending on an independent set.

## Limitations

Spectators can trigger false detections. Quiet audio, nearby courts, camera cuts, overlays, frozen frames and off-camera action can obscure a play. The editor can shorten a meaningful recovery or keep too much waiting. It cannot recover events absent from the recording. West Pomerania triggered a full-source fallback, which preserved the marked windows but saved no time.

## Package identity

Editor v17g.1 adds individual MP4 exports and a source-time index. It retains the v17g cut-selection logic, settings and all 25 weight files. The evaluation above applies to the automatic intervals, regardless of the chosen export format.

- Editor v17g.1 ZIP SHA-256 `f146ac1aeeceb6ee7a8e9f45cb1e800664bb09674b79500c70c67350eccc5c27`
- Original v17g ZIP SHA-256 `b89e2ad1efbf7921d1e3698af92391d553f5c18471b0318d358dd3dbc3b96251`
- Frozen v16s comparison archive SHA-256 `cb36b245f6c9f33457280ed620a04cbdd3724e20e6e8dea0fe4f6f01672ecdb3`
- [Manifest](editor/SHA256.json) · [Verification instructions](docs/HARDWARE.md#verify-a-download) · [License and attribution](THIRD_PARTY.md)
