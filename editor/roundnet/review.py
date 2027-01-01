"""Write a portable offline editor for a source-relative EDL."""
import argparse
import json
from pathlib import Path
from urllib.parse import urlparse

from .intervals import edl_parts, read_json, sha256


def create_review(edl_path, output, source=None, source_url=None):
    edl = read_json(edl_path)
    edl_parts(edl)
    if source and sha256(source) != edl["source_sha256"]:
        raise ValueError("Source fingerprint differs from EDL")
    if source_url and urlparse(source_url).scheme not in {"https", "http"}:
        raise ValueError("Expected a direct HTTP(S) video URL")
    payload = {"edl": edl, "proposalHash": sha256(edl_path),
               "sourceUrl": source_url or (Path(source).resolve().as_uri() if source else "")}
    # Embed JSON as inert data even if an imported EDL contains HTML.
    data = json.dumps(payload, ensure_ascii=True, allow_nan=False).replace("<", "\\u003c")
    template = Path(__file__).with_name("review.html").read_text(encoding="utf-8")
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    with Path(output).open("x", encoding="utf-8") as out:
        out.write(template.replace("{{SESSION}}", data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("edl", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--source-url", help="Direct preview URL for the same recording")
    args = parser.parse_args()
    create_review(args.edl, args.output, args.source, args.source_url)
