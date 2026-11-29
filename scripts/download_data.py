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


def download_file(url: str, dest_path: Path) -> Path:
    """Download a file using curl if available, otherwise requests with retry."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    import subprocess
    import shutil

    if shutil.which("curl.exe") or shutil.which("curl"):
        curl_cmd = shutil.which("curl.exe") or shutil.which("curl")
        print(f"Downloading with curl: {url} -> {dest_path}")
        cmd = [curl_cmd, "-L", "--retry", "5", "--retry-delay", "3", url, "-o", str(dest_path)]
        res = subprocess.run(cmd)
        if res.returncode == 0 and dest_path.exists() and dest_path.stat().st_size > 0:
            print(f"\nDownload completed: {dest_path.stat().st_size / (1024*1024):.2f} MB")
            return dest_path
        print("curl failed, falling back to requests...")

    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    print(f"Downloading with requests: {url}")
    with requests.get(url, stream=True, headers=headers, timeout=120) as response:
        response.raise_for_status()
        chunk_size = 1024 * 1024  # 1 MB
        with open(dest_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
    print("\nDownload completed.")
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
