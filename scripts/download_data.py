"""
scripts/download_data.py

Download and verify the raw MetroPT-3 dataset from the UCI Machine Learning Repository.
Calculates SHA256 checksums, extracts files, and saves metadata.
"""

import argparse
import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path
import requests

UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/791/metropt+3+dataset.zip"
EXPECTED_COLUMNS = [
    "timestamp",
    "TP2",
    "TP3",
    "H1",
    "DV_pressure",
    "Reservoirs",
    "Oil_temperature",
    "Motor_current",
    "COMP",
    "DV_eletric",
    "TOW_KM",
    "Flowmeter",
    "Signal1",
    "Signal2",
    "Signal3",
    "Signal4",
]

ANALOG_SENSOR_UNITS = {
    "TP2": "bar",
    "TP3": "bar",
    "H1": "bar",
    "DV_pressure": "bar",
    "Reservoirs": "bar",
    "Oil_temperature": "celsius",
    "Motor_current": "ampere",
}


def calculate_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Calculate SHA256 checksum of a file in chunks."""
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(chunk_size):
            sha256.update(chunk)
    return sha256.hexdigest()


CURL_ATTEMPTS = 20
STALL_BYTES_PER_SEC = 1024  # a connection slower than this ...
STALL_SECONDS = 60          # ... for this long is treated as stalled and resumed
# curl exit codes worth resuming: connect failure, partial file, timeout/stall,
# empty reply, TLS/receive errors. Others (e.g. 22 = HTTP 404) fail at once.
CURL_RETRY_CODES = {7, 18, 28, 35, 52, 55, 56}


def _partial_path(dest_path: Path) -> Path:
    return dest_path.with_name(dest_path.name + ".part")


def _download_with_curl(curl_cmd: str, url: str, part: Path) -> bool:
    """Resume ``part`` with curl until it completes; restart stalled connections."""
    import subprocess

    for attempt in range(1, CURL_ATTEMPTS + 1):
        cmd = [
            curl_cmd, "-L", "--fail", "-C", "-",
            "--speed-limit", str(STALL_BYTES_PER_SEC), "--speed-time", str(STALL_SECONDS),
            url, "-o", str(part),
        ]
        code = subprocess.run(cmd).returncode
        if code == 0:
            return True
        if code not in CURL_RETRY_CODES:
            print(f"curl exited with code {code}; not retrying")
            return False
        size = part.stat().st_size if part.exists() else 0
        print(f"curl attempt {attempt}/{CURL_ATTEMPTS} stopped at {size} bytes; resuming")
    return False


def _download_with_requests(url: str, part: Path) -> None:
    """Resume ``part`` with an HTTP Range request (or restart if the server ignores it)."""
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    offset = part.stat().st_size if part.exists() else 0
    if offset:
        headers["Range"] = f"bytes={offset}-"
    print(f"Downloading with requests: {url} (from byte {offset})")
    # timeout=(connect, read): a read stalled for STALL_SECONDS raises instead of hanging.
    with requests.get(url, stream=True, headers=headers, timeout=(30, STALL_SECONDS)) as response:
        response.raise_for_status()
        mode = "ab" if offset and response.status_code == 206 else "wb"
        with open(part, mode) as f:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)


def download_file(url: str, dest_path: Path) -> Path:
    """Download ``url`` to ``dest_path`` via a resumable ``.part`` file.

    The archive only appears under its final name once complete, so a stalled or
    interrupted download never leaves a truncated ``dest_path`` behind and the
    bytes already fetched are reused by the next attempt or the requests fallback.
    """
    import shutil

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part = _partial_path(dest_path)
    curl_cmd = shutil.which("curl.exe") or shutil.which("curl")
    done = False
    if curl_cmd:
        print(f"Downloading with curl: {url} -> {dest_path}")
        done = _download_with_curl(curl_cmd, url, part)
        if not done:
            print("curl failed, falling back to requests (keeping the partial file)...")
    if not done:
        _download_with_requests(url, part)
    if not part.exists() or part.stat().st_size == 0:
        raise RuntimeError(f"download of {url} produced no data")
    part.replace(dest_path)
    print(f"\nDownload completed: {dest_path.stat().st_size / (1024*1024):.2f} MB")
    return dest_path


def extract_zip(zip_path: Path, extract_dir: Path) -> list[Path]:
    """Extract zip archive and return list of extracted file paths."""
    print(f"Extracting {zip_path} to {extract_dir}...")
    extracted_files = []
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        for member in zip_ref.namelist():
            print(f" - {member}")
            zip_ref.extract(member, extract_dir)
            extracted_files.append(extract_dir / member)
    return extracted_files


def find_raw_csv(extract_dir: Path) -> Path:
    """Locate the primary MetroPT-3 CSV file."""
    csv_candidates = list(extract_dir.glob("*.csv")) + list(extract_dir.rglob("*.csv"))
    for p in csv_candidates:
        if "metropt" in p.name.lower() or "aircompressor" in p.name.lower():
            return p
    if csv_candidates:
        return csv_candidates[0]
    raise FileNotFoundError(f"No CSV file found in {extract_dir}")


def inspect_csv(csv_path: Path) -> dict:
    """Inspect CSV row count, columns, date range without loading everything at once if very large."""
    import pandas as pd

    print(f"Inspecting raw CSV: {csv_path}...")
    # Read first few rows to get column names and check format
    sample_df = pd.read_csv(csv_path, nrows=5)
    columns = list(sample_df.columns)

    # Count total rows
    total_rows = 0
    with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
        for _ in f:
            total_rows += 1
    data_rows = max(0, total_rows - 1)

    # Read first row timestamp and last row timestamp
    first_row = pd.read_csv(csv_path, nrows=1)
    # Read tail
    # In pandas, skiprows can be used to read last rows
    tail_df = pd.read_csv(csv_path, skiprows=max(1, total_rows - 10), header=None)
    # Check timestamp column name or index
    ts_col = "timestamp" if "timestamp" in columns else columns[0]
    first_ts = str(first_row.iloc[0][ts_col])
    last_ts = str(tail_df.iloc[-1][0])

    return {
        "columns": columns,
        "data_rows": data_rows,
        "first_timestamp": first_ts,
        "last_timestamp": last_ts,
    }


def main():
    parser = argparse.ArgumentParser(description="Download and verify MetroPT-3 dataset from UCI.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/raw"),
        help="Directory to save downloaded and extracted data (default: data/raw)",
    )
    parser.add_argument(
        "--url",
        type=str,
        default=UCI_ZIP_URL,
        help="Direct download URL for the dataset archive",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip downloading if the zip file already exists",
    )
    args = parser.parse_args()

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    zip_path = output_dir / "metropt_dataset.zip"

    if args.skip_download and zip_path.exists():
        print(f"Using existing archive: {zip_path}")
    else:
        download_file(args.url, zip_path)

    print("Computing SHA256 checksum of downloaded zip...")
    zip_sha256 = calculate_sha256(zip_path)
    zip_size_bytes = zip_path.stat().st_size
    print(f"Zip SHA256: {zip_sha256}")
    print(f"Zip Size:   {zip_size_bytes / (1024 * 1024):.2f} MB")

    extract_dir = output_dir / "extracted"
    extract_dir.mkdir(parents=True, exist_ok=True)
    extract_zip(zip_path, extract_dir)

    raw_csv_path = find_raw_csv(extract_dir)
    print(f"Primary CSV located at: {raw_csv_path}")

    print("Computing SHA256 checksum of extracted CSV...")
    csv_sha256 = calculate_sha256(raw_csv_path)
    csv_size_bytes = raw_csv_path.stat().st_size
    print(f"CSV SHA256: {csv_sha256}")
    print(f"CSV Size:   {csv_size_bytes / (1024 * 1024):.2f} MB")

    csv_info = inspect_csv(raw_csv_path)

    metadata = {
        "source": "UCI Machine Learning Repository",
        "dataset_name": "MetroPT-3 dataset (Air Compressor)",
        "dataset_id": 791,
        "url": args.url,
        "zip_file": zip_path.name,
        "zip_size_bytes": zip_size_bytes,
        "zip_sha256": zip_sha256,
        "raw_csv_file": raw_csv_path.name,
        "raw_csv_path": str(raw_csv_path.relative_to(output_dir.parent.parent)),
        "raw_csv_size_bytes": csv_size_bytes,
        "raw_csv_sha256": csv_sha256,
        "total_rows": csv_info["data_rows"],
        "columns": csv_info["columns"],
        "analog_sensors": list(ANALOG_SENSOR_UNITS.keys()),
        "analog_sensor_units": ANALOG_SENSOR_UNITS,
        "date_range": {
            "first_timestamp": csv_info["first_timestamp"],
            "last_timestamp": csv_info["last_timestamp"],
        },
    }

    meta_file = output_dir / "raw_metadata.json"
    with open(meta_file, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    print(f"\nMetadata saved to: {meta_file}")
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
