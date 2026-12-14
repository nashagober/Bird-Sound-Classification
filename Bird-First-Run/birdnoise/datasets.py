"""Restore and verify the exact bird and background audio used in this study."""

import argparse
import csv
import hashlib
import os
import re
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

FIELDS = (
    "recording_id", "species", "scientific_name", "recordist", "license", "source_url",
    "audio_url", "path", "quality", "gbif_key", "duration_s", "vocalization", "family",
    "noise_source_id", "noise_fold", "sha256",
)
MANIFESTS = Path(__file__).resolve().parents[1] / "manifests"
XC = "https://xeno-canto.org/sounds/uploaded/"
ESC = "https://raw.githubusercontent.com/karolpiczak/ESC-50/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6/audio/"
_request_lock = threading.Lock()
_last_request = 0.0


@contextmanager
def _stage(path, *, replace=False):
    """Publish a complete file in one step, keeping existing data by default."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
    try:
        yield temporary
        if replace:
            temporary.replace(path)
        elif os.name == "nt":
            temporary.rename(path)  # On Windows, rename fails if the target already exists.
        else:
            path.hardlink_to(temporary)
    finally:
        temporary.unlink(missing_ok=True)


def write_csv(path, fields, rows):
    with _stage(path, replace=True) as temporary:
        with temporary.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def permits_mixing(license_url):
    url = urlsplit(license_url)
    return url.hostname in {"creativecommons.org", "www.creativecommons.org"} and (
        url.path.lower().strip("/").split("/")[:2] in (
            ["licenses", "by"], ["licenses", "by-sa"], ["licenses", "by-nc"],
            ["licenses", "by-nc-sa"], ["publicdomain", "zero"],
        )
    )


def _download(row, destination):
    """Rate-limit Xeno-canto and publish only complete, verified recordings."""
    global _last_request
    url = row["audio_url"]
    request = Request(url, headers={"User-Agent": "BirdNoiseCourseProject/2.0"})
    for attempt in range(3):
        if url.startswith(XC):
            with _request_lock:
                time.sleep(max(0, 0.35 - (time.monotonic() - _last_request)))
                _last_request = time.monotonic()
        try:
            with _stage(destination) as temporary:
                with urlopen(request, timeout=30) as response, temporary.open("wb") as stream:
                    shutil.copyfileobj(response, stream)
                if sha256(temporary) != row["sha256"]:
                    raise ValueError(f"Downloaded SHA-256 differs for {row['recording_id']}.")
            return
        except (URLError, TimeoutError, ConnectionError) as error:
            if attempt == 2 or (isinstance(error, HTTPError) and error.code not in {429, 500, 502, 503, 504}):
                raise OSError(f"Could not download {row['recording_id']}: {error}") from error
            time.sleep(2 ** (attempt + 1))


def restore(manifest, directory):
    """Check local files first. Only missing recordings require a network connection."""
    rows = read_csv(manifest)
    root = directory.resolve()
    target = root / manifest.name
    if not rows:
        raise ValueError(f"Empty source manifest: {manifest}")
    if target.exists() and read_csv(target) != rows:
        raise FileExistsError(f"Different manifest at {target}. Choose a new --data folder.")
    seen, missing = set(), []
    for row in rows:
        relative = Path(row["path"])
        path = (root / relative).resolve()
        if (relative.is_absolute() or ".." in relative.parts or not path.is_relative_to(root)
                or path.suffix.lower() not in {".mp3", ".wav", ".ogg", ".flac"} or path in seen):
            raise ValueError(f"Invalid or duplicate audio path: {relative}")
        seen.add(path)
        if not re.fullmatch("[a-f0-9]{64}", row["sha256"]) or not row["audio_url"].startswith((XC, ESC)):
            raise ValueError(f"Invalid checksum or audio URL for {row['recording_id']}.")
        if not path.exists():
            missing.append((row, path))
        elif not path.is_file() or sha256(path) != row["sha256"]:
            raise FileExistsError(f"Existing audio differs at {path}. Choose a new --data folder.")

    print(f"{manifest.name} | {len(rows) - len(missing)} cached, {len(missing)} to download", flush=True)
    if missing:
        with ThreadPoolExecutor(max_workers=5) as pool:
            for index, _ in enumerate(pool.map(lambda pair: _download(*pair), missing), 1):
                if index % 25 == 0 or index == len(missing):
                    print(f"Verified {index}/{len(missing)} downloads", flush=True)
    if not target.exists():
        with _stage(target) as temporary:
            shutil.copyfile(manifest, temporary)
    print(f"Verified {len(rows)} recordings for {manifest.name}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Destination or existing audio folder")
    args = parser.parse_args()
    try:
        for name in ("birds.csv", "noise.csv"):
            restore(MANIFESTS / name, args.data)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
