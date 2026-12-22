"""Daily tone of the world's stock-market news, from the GDELT Knowledge Graph 1.0.

One file per UTC day, holding every article GDELT read that day with the
organisations it names and its tone: the percentage of positive words minus the
percentage of negative words. A day's file goes online at about 07:00 UTC the next
day, so it is available before the US market opens. The archive is about 180 GB
compressed; files are read in memory and only daily averages are kept.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

from .universe import ticker_of

URL = "https://storage.googleapis.com/data.gdeltproject.org/gkg/{:%Y%m%d}.gkg.csv.zip"
MARKET = "_MARKET"
THEME = b"ECON_STOCKMARKET"

_ticker = lru_cache(maxsize=500_000)(ticker_of)


def daily_tone(lines: Iterable[bytes]) -> dict[str, tuple[int, float]]:
    """Article count and mean tone, for the whole market and for each company.

    Only articles tagged with the stock-market theme count. An article naming a
    company twice under two spellings counts once for that company.
    """
    count: dict[str, int] = {}
    total: dict[str, float] = {}
    for line in lines:
        if THEME not in line:
            continue
        fields = line.split(b"\t")
        if len(fields) < 8 or THEME not in fields[3]:
            continue
        try:
            articles = int(fields[1])
            tone = float(fields[7].split(b",", 1)[0])
        except ValueError:
            continue
        names = fields[6].decode("utf-8", "replace").split(";")
        keys = {ticker for name in names if (ticker := _ticker(name))}
        keys.add(MARKET)
        for key in keys:
            count[key] = count.get(key, 0) + articles
            total[key] = total.get(key, 0.0) + articles * tone
    return {key: (count[key], total[key] / count[key]) for key in count if count[key]}


def fetch_day(day: date, attempts: int = 5) -> dict[str, tuple[int, float]] | None:
    """Tone of one day, or None when GDELT has no file for it."""
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(URL.format(day), timeout=120) as response:
                archive = zipfile.ZipFile(io.BytesIO(response.read()))
            with archive.open(archive.namelist()[0]) as handle:
                return daily_tone(handle.read().split(b"\n"))
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return None
            failure: Exception = error
        except (OSError, zipfile.BadZipFile) as error:
            failure = error
        time.sleep(2**attempt)
    raise RuntimeError(f"GDELT file for {day} could not be read") from failure


def _save_day(job: tuple[date, Path]) -> None:
    day, path = job
    tones = fetch_day(day)
    lines = [] if tones is None else [f"{k},{n},{t:.5f}" for k, (n, t) in sorted(tones.items())]
    partial = path.with_suffix(".tmp")
    partial.write_text("\n".join(lines))
    partial.rename(path)


def download(start: date, end: date, cache: Path, workers: int = 4) -> None:
    """Fetch every missing day into `cache`; safe to stop and start again."""
    cache.mkdir(parents=True, exist_ok=True)
    days = [start + timedelta(n) for n in range((end - start).days + 1)]
    jobs = [(d, cache / f"{d}.csv") for d in days if not (cache / f"{d}.csv").exists()]
    with ProcessPoolExecutor(workers) as pool:
        for done, _ in enumerate(pool.map(_save_day, jobs), 1):
            if done % 100 == 0:
                print(f"{done}/{len(jobs)}", flush=True)


def combine(cache: Path, output: Path) -> None:
    """Merge the daily files into one compressed table."""
    # mtime=0 keeps the file identical from one build to the next
    with (
        open(output, "wb") as raw,
        gzip.GzipFile("", "wb", fileobj=raw, mtime=0) as packed,
        io.TextIOWrapper(packed, newline="") as text,
    ):
        writer = csv.writer(text, lineterminator="\n")
        writer.writerow(["day", "key", "articles", "tone"])
        for path in sorted(cache.glob("*.csv")):
            for line in path.read_text().splitlines():
                writer.writerow([path.stem, *line.split(",")])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=date.fromisoformat, default=date(2013, 4, 1))
    parser.add_argument("--end", type=date.fromisoformat, default=date(2026, 12, 18))
    parser.add_argument("--cache", type=Path, default=Path("cache/gdelt"))
    parser.add_argument("--output", type=Path, default=Path("data/gdelt_daily.csv.gz"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    download(args.start, args.end, args.cache, args.workers)
    combine(args.cache, args.output)
