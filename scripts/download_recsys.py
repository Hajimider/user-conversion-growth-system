from __future__ import annotations

import argparse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def _download_part(url: str, path: Path, start: int, end: int) -> None:
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=120) as response, path.open("wb") as handle:
                if response.status not in {200, 206}:
                    raise RuntimeError(f"unexpected HTTP status {response.status}")
                handle.write(response.read())
            expected = end - start + 1
            if path.stat().st_size != expected:
                raise OSError(f"range {start}-{end}: expected {expected} bytes, got {path.stat().st_size}")
            return
        except Exception:
            if attempt == 2:
                raise


def download(url: str, output: Path, chunk_size: int, workers: int) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(request, timeout=60) as response:
        total = int(response.headers["Content-Length"])
    parts_dir = output.with_name(output.name + ".parts")
    parts_dir.mkdir(exist_ok=True)
    ranges = [(start, min(start + chunk_size, total) - 1) for start in range(0, total, chunk_size)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = []
        for index, (start, end) in enumerate(ranges):
            part = parts_dir / f"{index:04d}.part"
            if part.exists() and part.stat().st_size == end - start + 1:
                continue
            futures.append(pool.submit(_download_part, url, part, start, end))
        for future in as_completed(futures):
            future.result()
    with output.open("wb") as target:
        for index in range(len(ranges)):
            target.write((parts_dir / f"{index:04d}.part").read_bytes())
    if output.stat().st_size != total:
        raise OSError(f"assembled archive size mismatch: expected {total}, got {output.stat().st_size}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the official RecSys 2025 archive with resumable HTTP ranges")
    parser.add_argument("--url", default="https://data.recsys.synerise.com/dataset/challenge_dataset.tar.gz")
    parser.add_argument("--output", default="data/raw/challenge_dataset.tar.gz")
    parser.add_argument("--chunk-mb", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    download(args.url, Path(args.output), args.chunk_mb * 1024 * 1024, args.workers)
    print(f"downloaded {args.output}")


if __name__ == "__main__":
    main()
