# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Launch a local Halos Safety Reasoner dashboard or export it for offline review."""

import argparse
import functools
import http.server
import re
import tempfile
from pathlib import Path
from urllib.parse import unquote, urlsplit


class ReviewHandler(http.server.SimpleHTTPRequestHandler):
    """Serve the UI and review assets, including byte-range reads for video seeking."""

    def __init__(self, *args, evaluation, **kwargs):
        self.evaluation = evaluation
        self.byte_count = None
        super().__init__(*args, **kwargs)

    def translate_path(self, path):
        route = unquote(urlsplit(path).path)
        if route in ("/", "/index.html", "/app.js", "/style.css"):
            return str(Path(__file__).with_name(route.strip("/") or "index.html"))
        base = Path(self.directory)
        file = (base / route.removeprefix("/data/")).resolve()
        if route.startswith("/data/") and file.is_relative_to(base) and file.is_file():
            return str(file)
        return str(base / ".missing")

    def send_head(self):
        route = urlsplit(self.path).path
        case = re.fullmatch(r"/data/([0-9]{1,10})/case\.json", route)
        if self.evaluation and case:
            try:
                self.evaluation.prepare_case(int(case[1]))
            except IndexError:
                self.send_error(404)
                return None
            except (ValueError, OSError, KeyError) as error:
                self.log_error("Could not load rollout: %s", error)
                self.send_error(500, "Could not load rollout; see the server terminal")
                return None
        file = Path(self.translate_path(self.path))
        if file.suffix != ".mp4" or not file.is_file() or "Range" not in self.headers:
            return super().send_head()
        size = file.stat().st_size
        match = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers["Range"])
        if match and any(match.groups()):
            first, last = match.groups()
            start = int(first) if first else max(0, size - int(last))
            end = min(int(last), size - 1) if first and last else size - 1
            if start <= end:
                stream = file.open("rb")
                stream.seek(start)
                self.byte_count = end - start + 1
                self.send_response(206)
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.send_header("Content-Length", str(self.byte_count))
                self.end_headers()
                return stream
        self.send_response(416)
        self.send_header("Content-Range", f"bytes */{size}")
        self.end_headers()
        return None

    def copyfile(self, source, outputfile):
        if self.byte_count is None:
            return super().copyfile(source, outputfile)
        remaining = self.byte_count
        while remaining:
            chunk = source.read(min(remaining, 64 * 1024))
            if not chunk:
                break
            outputfile.write(chunk)
            remaining -= len(chunk)

    def list_directory(self, path):
        self.send_error(404)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output_dir", type=Path, help="Halos Safety Reasoner evaluation or exported review"
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--export",
        type=Path,
        metavar="DIRECTORY",
        help="prepare a portable review in a new directory and exit",
    )
    args = parser.parse_args()
    output = args.output_dir.expanduser().resolve()
    if not output.is_dir():
        parser.error(f"Directory does not exist: {output}")
    if args.export and (args.export.exists() or not args.export.parent.is_dir()):
        parser.error("--export requires a new directory under an existing parent")
    with tempfile.TemporaryDirectory(
        dir=args.export.parent if args.export else None
    ) as temp:
        review = output
        evaluation = None
        if not (output / "review.json").is_file():
            if not (output / "result_index.parquet").is_file():
                parser.error(
                    "Expected result_index.parquet from a completed evaluation or review.json"
                )
            try:
                from halos_safe.evaluators.closed_loop.reasoner.export_review import (
                    Evaluation,
                )
            except ImportError as error:
                parser.error(
                    f"Use the tutorial Halos Safety Reasoner environment to read native results ({error})"
                )
            review = Path(temp).resolve() / "review"
            review.mkdir()
            evaluation = Evaluation(output, review)
        if args.export:
            if evaluation is None:
                parser.error("This directory is already a portable review")
            for number in range(len(evaluation.cases)):
                evaluation.prepare_case(number)
            review.rename(args.export)
            print(f"Exported {args.export}")
            return
        handler = functools.partial(
            ReviewHandler, directory=str(review), evaluation=evaluation
        )
        with http.server.ThreadingHTTPServer(
            ("127.0.0.1", args.port), handler
        ) as server:
            print(f"Open http://127.0.0.1:{server.server_port}/", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()
