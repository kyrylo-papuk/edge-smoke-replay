#!/usr/bin/env python3
"""Downloads every clip of data/clips_manifest.csv into data/clips/ and checks its SHA-256.

Standard library only. Two kinds of rows:
  video_file  - a single file (Wikimedia Commons), saved as local_path.
  zip_member  - one member of a published archive (FIRESENSE on Zenodo). The archive is
                downloaded once into data/clips/_archives/, checked against archive_md5,
                and the member is extracted to local_path.
A file that already exists with the right SHA-256 is skipped, so the script can be re-run.
Wikimedia rate-limits bulk downloads (HTTP 429): the script waits and retries.
"""
import argparse
import csv
import hashlib
import shutil
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

USER_AGENT = "edge-smoke-replay/0.1 (research replay benchmark; python-urllib)"


def digest(path, algo="sha256"):
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(url, target, retries=5, pause=3.0):
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    for attempt in range(retries):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=120) as response, open(partial, "wb") as out:
                shutil.copyfileobj(response, out, 1 << 20)
            partial.replace(target)
            time.sleep(pause)  # be polite to the hosts between files
            return
        except urllib.error.HTTPError as exc:
            if exc.code != 429 or attempt == retries - 1:
                raise
            wait = 30 * (attempt + 1)
            print(f"  HTTP 429, waiting {wait} s", flush=True)
            time.sleep(wait)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", default="data/clips_manifest.csv")
    parser.add_argument("--out", default="data/clips")
    args = parser.parse_args()

    out = Path(args.out)
    with open(args.manifest, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    failures = 0
    for row in rows:
        target = out / row["local_path"]
        if target.is_file() and digest(target) == row["sha256"]:
            print(f"ok (cached)  {row['clip_id']}")
            continue
        try:
            if row["download_kind"] == "video_file":
                download(row["download_url"], target)
            elif row["download_kind"] == "zip_member":
                archive = out / "_archives" / (row["archive_md5"] + ".zip")
                if not archive.is_file() or digest(archive, "md5") != row["archive_md5"]:
                    print(f"downloading archive for {row['clip_id']} (large, once)", flush=True)
                    download(row["download_url"], archive)
                    if digest(archive, "md5") != row["archive_md5"]:
                        raise ValueError("archive MD5 mismatch")
                with zipfile.ZipFile(archive) as z:
                    member = next(n for n in z.namelist() if n.endswith(row["archive_member"]))
                    with z.open(member) as src, open(target, "wb") as dst:
                        shutil.copyfileobj(src, dst)
            else:
                raise ValueError(f"unknown download_kind {row['download_kind']!r}")
            actual = digest(target)
            if actual != row["sha256"]:
                raise ValueError(f"SHA-256 mismatch: {actual}")
            print(f"ok           {row['clip_id']}", flush=True)
        except Exception as exc:  # report every failing clip, then exit non-zero
            failures += 1
            print(f"FAILED       {row['clip_id']}: {exc}", file=sys.stderr, flush=True)
    print(f"{len(rows) - failures}/{len(rows)} clips ready in {out}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
