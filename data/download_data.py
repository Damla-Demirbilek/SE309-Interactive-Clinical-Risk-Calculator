"""Download the UCI Heart Disease data (Cleveland + three external centres).

Source: https://archive.ics.uci.edu/dataset/45/heart+disease (CC BY 4.0)

Cleveland is used for training and testing. Hungary, Switzerland and
VA Long Beach are used only for external validation.

The files are saved as CSV with column names. Values are kept as they
are in the original files ("?" marks a missing value); cleaning is done
later in src/data_prep.py.

Usage:
    python data/download_data.py           # download missing files
    python data/download_data.py --force   # download everything again
"""

import argparse
import csv
import io
import urllib.request
import zipfile
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent
EXTERNAL_DIR = DATA_DIR / "external"

BASE_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/"
ZIP_URL = "https://archive.ics.uci.edu/static/public/45/heart+disease.zip"

# The 14 attributes used in the processed files, in this order.
COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num",
]

# UCI file name -> where we save it, and the number of rows we expect.
DATASETS = {
    "processed.cleveland.data": (DATA_DIR / "heart_cleveland.csv", 303),
    "processed.hungarian.data": (EXTERNAL_DIR / "heart_hungary.csv", 294),
    "processed.switzerland.data": (EXTERNAL_DIR / "heart_switzerland.csv", 123),
    "processed.va.data": (EXTERNAL_DIR / "heart_va.csv", 200),
}


def fetch(url, timeout=30):
    """Return the content of a URL as bytes."""
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return response.read()


def parse_rows(raw_bytes):
    """Split a processed .data file into rows of 14 values."""
    # the old UCI files are not UTF-8, latin-1 reads every byte
    text = raw_bytes.decode("latin-1")
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line:  # skip empty lines at the end of the file
            continue
        values = [value.strip() for value in line.split(",")]
        # every row must have exactly the 14 attributes, otherwise the file is broken
        if len(values) != len(COLUMNS):
            raise ValueError(f"Expected {len(COLUMNS)} values, got {len(values)}: {line}")
        rows.append(values)
    return rows


def save_csv(rows, path):
    """Write the rows as a CSV file with the column names as the first line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        writer.writerows(rows)


def read_from_zip(zip_bytes, file_name):
    """Find a file inside the UCI zip (it may sit in a subfolder)."""
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
        for member in archive.namelist():
            if Path(member).name == file_name:
                return archive.read(member)
    raise FileNotFoundError(f"{file_name} not found in {ZIP_URL}")


def download_data(force=False):
    """Download every dataset that is missing (or all of them if force=True).

    Returns a dict that maps each saved file to its number of rows.
    """
    zip_bytes = None
    saved = {}

    for file_name, (path, expected_rows) in DATASETS.items():
        # a file that is already downloaded is not downloaded again
        if path.exists() and not force:
            print(f"Already there: {path.relative_to(DATA_DIR.parent)}")
            continue

        try:
            raw = fetch(BASE_URL + file_name)
        except OSError:
            # The old file links sometimes fail; the zip has the same files.
            if zip_bytes is None:
                print("Direct link failed, downloading the UCI zip instead...")
                zip_bytes = fetch(ZIP_URL, timeout=60)
            raw = read_from_zip(zip_bytes, file_name)

        rows = parse_rows(raw)
        save_csv(rows, path)
        saved[path] = len(rows)

        # compare with the row count from the UCI documentation (303, 294, 123, 200)
        note = "" if len(rows) == expected_rows else f" (expected {expected_rows})"
        print(f"Saved {path.relative_to(DATA_DIR.parent)}: {len(rows)} rows{note}")

    return saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="download the files again")
    args = parser.parse_args()
    download_data(force=args.force)
