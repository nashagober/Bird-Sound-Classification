"""Acquire public recordings and preserve their source metadata."""

import argparse
import csv
import hashlib
import io
import json
import random
import re
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

from .constants import DEFAULT_SEED, FOLDS, SPECIES

GBIF = "https://api.gbif.org/v1/occurrence"
XC_KEY = "b1047888-ae52-4179-9dd5-5448ea342a24"
XC = "https://xeno-canto.org"
AUDUBON_CORE = "http://rs.tdwg.org/ac/terms/Multimedia"
RATING = "http://ns.adobe.com/xap/1.0/Rating"
SOUND = "http://purl.org/dc/elements/1.1/type"
ESC = "https://raw.githubusercontent.com/karolpiczak/ESC-50/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6"
OTHER_SPECIES = (("American Robin", "Turdus migratorius"), ("Black-capped Chickadee", "Poecile atricapillus"))
FIELDS = (
    "recording_id", "species", "scientific_name", "recordist", "license", "source_url",
    "audio_url", "path", "quality", "gbif_key", "duration_s", "vocalization", "family",
    "noise_source_id", "noise_fold", "sha256",
)
NETWORK_ERRORS = (URLError, TimeoutError, ConnectionError)
MEDIA_SUFFIXES = {".mp3", ".ogg", ".wav", ".flac"}
_transfer_lock = threading.Lock()
_last_audio_request = 0.0


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    with temporary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def request(url):
    return Request(url, headers={"User-Agent": "BirdNoiseCourseProject/1.0 (research data retrieval)"})


def get_bytes(url):
    for attempt in range(3):
        try:
            with urlopen(request(url), timeout=25) as response:
                return response.read()
        except NETWORK_ERRORS as error:
            if attempt == 2 or (isinstance(error, HTTPError) and error.code not in {429, 500, 502, 503, 504}):
                raise
            time.sleep(2 ** (attempt + 1))
    raise RuntimeError("Unreachable retry state")


def parse_duration(text):
    units = {"h": 3600, "m": 60, "s": 1}
    if str(text).strip().isdigit():
        return int(text)
    return sum(float(value) * units[unit] for value, unit in re.findall(r"([\d.]+)\s*([hms])", str(text)))


def permits_mixing(license_url):
    license_path = urlsplit(license_url).path.lower().strip("/").split("/")
    return license_path[:2] in (
        ["licenses", "by"], ["licenses", "by-sa"], ["licenses", "by-nc"],
        ["licenses", "by-nc-sa"], ["publicdomain", "zero"],
    ) and urlsplit(license_url).hostname in {"creativecommons.org", "www.creativecommons.org"}


def get_gbif_candidates(common, scientific, seed):
    parameters = {
        "datasetKey": XC_KEY,
        "scientificName": scientific,
        "mediaType": "Sound",
        "decimalLatitude": "24,52",
        "decimalLongitude": "-95,-66",
        "limit": 300,
    }
    candidates = {}
    for offset in range(0, 1200, 300):
        query = urlencode({**parameters, "offset": offset})
        page = json.loads(get_bytes(f"{GBIF}/search?{query}"))
        for item in page["results"]:
            source_id = str(item.get("catalogNumber", ""))
            latitude, longitude = item.get("decimalLatitude"), item.get("decimalLongitude")
            if not (
                re.fullmatch(r"XC\d+", source_id)
                and item.get("countryCode") in {"US", "CA"}
                and latitude is not None and 24 <= latitude <= 52
                and longitude is not None and -95 <= longitude <= -66
                and item.get("species", scientific) == scientific
            ):
                continue
            media = next((entry for entry in item.get("media", []) if entry.get("type") == "Sound"), {})
            license_url = (media.get("license") or "").replace("http://", "https://")
            url = media.get("identifier", "")
            suffix = Path(urlsplit(url).path).suffix.lower()
            duration = parse_duration(media.get("description"))
            recordist = (media.get("creator") or item.get("recordedBy") or "").strip()
            if (
                not permits_mixing(license_url) or not recordist or duration < 5
                or urlsplit(url).hostname != "xeno-canto.org" or suffix not in MEDIA_SUFFIXES
            ):
                continue
            candidates[source_id] = {
                "recording_id": source_id, "species": common, "scientific_name": scientific,
                "recordist": recordist, "license": license_url, "source_url": f"{XC}/{source_id[2:]}",
                "audio_url": url, "path": f"xc/{source_id}{suffix}", "quality": "",
                "gbif_key": item["key"], "duration_s": duration,
                "vocalization": item.get("behavior") or "", "family": "",
                "noise_source_id": "", "noise_fold": "", "sha256": "",
                "session": (recordist.casefold(), str(item.get("eventDate", ""))[:10],
                            round(latitude, 2), round(longitude, 2)),
            }
        if page.get("endOfRecords") or not page["results"]:
            break
    ordered = sorted(candidates.values(), key=lambda row: row["recording_id"])
    random.Random(f"{seed}/{scientific}").shuffle(ordered)
    ordered.sort(key=lambda row: min(6, int(row["duration_s"] // 5)), reverse=True)
    return ordered


def inspect_gbif(row, excluded_background):
    entry = json.loads(get_bytes(f"{GBIF}/{row['gbif_key']}/verbatim"))
    records = entry.get("extensions", {}).get(AUDUBON_CORE, [])
    sound = next((record for record in records if record.get(SOUND) == "Sound"), {})
    quality = {"5": "A", "4": "B"}.get(str(sound.get(RATING, "")))
    if not quality:
        return None
    background = entry.get("http://rs.tdwg.org/dwc/terms/associatedTaxa", "").casefold()
    if any(scientific.casefold() in background for scientific in excluded_background):
        return None
    return {**row, "quality": quality}


def transfer(row, directory):
    """Cache intact files and make each completed download atomic."""
    global _last_audio_request

    destination = directory / row["path"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    expected = row.get("sha256")
    if destination.is_file() and destination.stat().st_size > 1024:
        checksum = sha256(destination)
        if not expected or checksum == expected:
            return {**row, "sha256": checksum}

    for attempt in range(3):
        temporary = destination.with_suffix(destination.suffix + ".part")
        try:
            if row["audio_url"].startswith(XC + "/"):
                with _transfer_lock:
                    time.sleep(max(0, 0.35 - (time.monotonic() - _last_audio_request)))
                    _last_audio_request = time.monotonic()
            with urlopen(request(row["audio_url"]), timeout=30) as response:
                content_type = response.headers.get_content_type()
                if not (content_type.startswith("audio/") or content_type == "application/octet-stream"):
                    raise ValueError(f"{row['recording_id']} returned {content_type}")
                with temporary.open("wb") as file:
                    shutil.copyfileobj(response, file)
            if temporary.stat().st_size <= 1024:
                raise ValueError(f"{row['recording_id']} returned an incomplete audio file")
            checksum = sha256(temporary)
            if expected and expected != checksum:
                raise ValueError(f"SHA-256 changed for {row['recording_id']}")
            temporary.replace(destination)
            return {**row, "sha256": checksum}
        except NETWORK_ERRORS as error:
            if attempt == 2 or (isinstance(error, HTTPError) and error.code not in {429, 500, 502, 503, 504}):
                raise
            time.sleep(2 ** (attempt + 1))
        finally:
            temporary.unlink(missing_ok=True)
    raise RuntimeError("Unreachable retry state")


def transfer_or_skip(row, directory):
    try:
        return transfer(row, directory)
    except (ValueError, *NETWORK_ERRORS) as error:
        print(f"Skipping {row['recording_id']}: {error}", flush=True)
        return None


def choose_xc(directory, common, scientific, count, seed, as_noise=False):
    candidates = get_gbif_candidates(common, scientific, seed)
    print(f"{common} | {len(candidates)} candidates with eligible geography, license, and duration", flush=True)
    exclusions = [name for _, name in SPECIES if name != scientific]
    selected = []
    sessions = set()
    checksums = set()
    with ThreadPoolExecutor(max_workers=6) as pool:
        for index in range(0, len(candidates), 24):
            batch = candidates[index:index + 24]
            inspected = pool.map(lambda row: inspect_gbif(row, exclusions), batch)
            eligible = []
            for row in inspected:
                if row is not None and (not row["session"][1] or row["session"] not in sessions):
                    if row["session"][1]:
                        sessions.add(row["session"])
                    eligible.append(row)
            for result in pool.map(lambda row: transfer_or_skip(row, directory), eligible[:count-len(selected)]):
                if result is None or result["sha256"] in checksums:
                    continue
                checksums.add(result["sha256"])
                result.pop("session")
                if as_noise:
                    result.update(family="animal", noise_source_id=result["recording_id"])
                selected.append(result)
            if len(selected) == count:
                break
    print(f"{common} | acquired {len(selected)}/{count} A/B recordings", flush=True)
    return selected


def get_esc(directory, per_fold, seed):
    metadata = list(csv.DictReader(io.StringIO(get_bytes(f"{ESC}/meta/esc50.csv").decode("utf-8"))))
    chosen = []
    for fold in range(1, FOLDS + 1):
        rows = [row for row in metadata if int(row["fold"]) == fold and int(row["target"]) >= 10]
        random.Random(f"{seed}/esc/{fold}").shuffle(rows)
        rows = sorted(rows, key=lambda row: row["category"])
        by_category = {}
        for row in rows:
            by_category.setdefault(row["category"], []).append(row)
        categories = list(by_category.values())
        random.Random(f"{seed}/esc-categories/{fold}").shuffle(categories)
        ranked = [category[i] for i in range(max(map(len, categories))) for category in categories if i < len(category)]
        selected_sources = set()
        for row in ranked:
            if row["src_file"] in selected_sources:
                continue
            filename = row["filename"]
            source = row["src_file"]
            chosen.append({
                "recording_id": f"ESC-{Path(filename).stem}", "species": "", "scientific_name": "",
                "recordist": "Karol J. Piczak / Freesound contributors",
                "license": "https://creativecommons.org/licenses/by-nc/3.0/",
                "source_url": f"https://freesound.org/s/{source}/", "audio_url": f"{ESC}/audio/{filename}",
                "path": f"esc50/{filename}", "quality": "", "gbif_key": "",
                "duration_s": 5, "vocalization": row["category"], "family": "esc50",
                "noise_source_id": f"Freesound-{source}", "noise_fold": fold, "sha256": "",
            })
            selected_sources.add(source)
            if len(selected_sources) >= per_fold:
                break
    with ThreadPoolExecutor(max_workers=6) as pool:
        return [result for result in pool.map(lambda row: transfer_or_skip(row, directory), chosen) if result]


def acquire(directory, per_species, esc_per_fold, animal_per_species, seed):
    directory.mkdir(parents=True, exist_ok=True)
    birds = []
    for common, scientific in SPECIES:
        birds.extend(choose_xc(directory, common, scientific, per_species, seed))
        write_csv(directory / "birds.csv", FIELDS, birds)
    if any(sum(row["species"] == name for row in birds) < FOLDS for name, _ in SPECIES):
        raise RuntimeError("At least five usable independent recordings per species are required.")
    noise = get_esc(directory, esc_per_fold, seed) if esc_per_fold else []
    if animal_per_species:
        for common, scientific in OTHER_SPECIES:
            selected = choose_xc(directory, common, scientific, animal_per_species, seed, as_noise=True)
            for index, row in enumerate(selected):
                row["noise_fold"] = 1 + index % FOLDS
            noise.extend(selected)
    if noise:
        write_csv(directory / "noise.csv", FIELDS, noise)
    print(f"Stored {len(birds)} bird sources and {len(noise)} noise sources in {directory}", flush=True)


def restore(manifest, directory):
    rows = read_csv(manifest)
    root = directory.resolve()
    for row in rows:
        path = (root / row["path"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Audio path must stay in the dataset directory: {row['path']}")
        if not row.get("sha256") or not row.get("audio_url", "").startswith((XC + "/", ESC + "/")):
            raise ValueError("Restore requires the checksum and a supported public source URL.")
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(lambda row: transfer(row, root), rows))
    write_csv(root / manifest.name, tuple(rows[0]), rows)
    print(f"Verified and restored {len(rows)} rows from {manifest.name}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch", help="Query GBIF and download public Xeno-canto and ESC-50 audio")
    fetch.add_argument("--data", type=Path, required=True)
    fetch.add_argument("--per-species", type=int, default=60, choices=range(5, 61), metavar="5..60")
    fetch.add_argument("--esc-per-fold", type=int, default=10)
    fetch.add_argument("--animal-per-species", type=int, default=10)
    fetch.add_argument("--seed", type=int, default=DEFAULT_SEED)
    exact = commands.add_parser("restore", help="Download the exact files in a frozen manifest")
    exact.add_argument("--manifest", type=Path, required=True)
    exact.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "fetch":
        if args.esc_per_fold < 0 or args.animal_per_species < 0:
            parser.error("Noise recording counts must be zero or positive.")
        acquire(args.data, args.per_species, args.esc_per_fold, args.animal_per_species, args.seed)
    else:
        restore(args.manifest, args.data)


if __name__ == "__main__":
    main()
