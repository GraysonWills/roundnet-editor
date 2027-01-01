# Roundnet Editor v17g

**Status** · Experimental recovery candidate. The comparison baseline is v16s.

## Intended use

Condense a single continuous game recorded from a court-side view. Review the edit locally before publishing. This release performs inference without supplying any point timestamps.

## What changed

The editor first runs the prior serve, retry and rally detectors. V17g adjusts the right edge of eligible clips. It uses audiovisual and motion-only timing estimates, player posture and evidence of delayed reactions. The final reaction safeguards can cancel a cut or keep up to 3.6 seconds beyond v16s. A separate rule retains a stranded final fragment of up to six seconds. Positive ticks in the edit list shorten a clip and negative ticks extend it. Each tick is 0.1 seconds.

[Model settings](editor/docs/results/serve-readout/tail.json) · [Inference code](editor/roundnet/serve_tail_runtime.py) · [Reaction rules](editor/roundnet/serve_tail_response.py)

## Evaluation

Eight tournament recordings came from previously unused intervals across seven broadcasts. Several games share players or camera setups with earlier material. Independent AI reviews marked the available serve windows, stopped attempts, terminal exchanges and reactions. The evaluation checks the complete marked windows, including available footage around each contact.

| Metric across eight recordings | Frozen v16s | Calibrated v17g |
| --- | ---: | ---: |
| Complete serve windows | 430 / 438 | 438 / 438 |
| Complete terminal windows | 245 / 280 | 280 / 280 |
| Marked footage missing | 50.832 s | 0 s |
| Remaining verified post-rally wait | 358.27 s | 325.32 s |
| Total playback | 1:12:27 | 1:12:50 |

V17g removed 32.95 seconds of additional post-rally waiting. Restoring reactions and context made playback 23.04 seconds longer overall. The final counts are bounded by the actual source duration. A millisecond-rounded annotation extended 0.333 milliseconds beyond the last frame in one game.

**All eight games contributed to calibration.** Two earlier candidates, v17s and v17x, failed on the final blind pair. V17g was subsequently fitted to protect those missed reactions and tolerate small shifts in the estimated timing of activity. Its replay scores cannot establish a zero-miss rate on unseen footage. The separate timestamp-assisted edits are excluded from all results here.

## Limitations

Quiet audio, spectators, other courts, broadcast freezes and off-camera chases can obscure the result. The editor can retain too much downtime or shorten a meaningful recovery. It cannot reconstruct footage absent from the broadcast. A full-source fallback was triggered on one of the eight recordings.

## Package identity

- Archive SHA-256 `b89e2ad1efbf7921d1e3698af92391d553f5c18471b0318d358dd3dbc3b96251`
- Frozen baseline archive SHA-256 `cb36b245f6c9f33457280ed620a04cbdd3724e20e6e8dea0fe4f6f01672ecdb3`
- [Checksums of the packaged files](editor/SHA256.json)
- [Ultralytics pose encoder license](editor/weights/Ultralytics-LICENSE.txt)

The package contains checkpoint provenance, including earlier split identifiers, and a third-party YOLO26m pose checkpoint. Check the applicable licensing terms before distributing it beyond this private repository.
