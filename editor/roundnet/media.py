"""Inspect input media streams, including cover-art dispositions."""
import json
import subprocess


def probe(path):
    data = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)
    ])
    return json.loads(data)


def first_stream(info, kind):
    return next((s for s in info["streams"] if s["codec_type"] == kind
                 and not s.get("disposition", {}).get("attached_pic")), None)


def video_selection(path):
    info = probe(path)
    selected = first_stream(info, "video")
    if selected is None:
        raise ValueError(f"source contains no video stream with moving footage: {path}")
    first = next(s for s in info["streams"] if s["codec_type"] == "video")
    # Existing cache identities used the first video stream. Change them only
    # when we must skip embedded artwork that used to be selected.
    override = [selected["index"]] if first["index"] != selected["index"] else []
    return selected, override
