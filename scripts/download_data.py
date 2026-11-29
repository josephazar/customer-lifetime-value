"""Download the public dataset used by case studies 1 and 2.

    python scripts/download_data.py online-retail

This fetches Online Retail II from the UCI Machine Learning Repository (about 45 MB,
CC BY 4.0), stacks its two yearly sheets and writes data/raw/online_retail_II.csv
(1,067,371 rows). Reading the Excel file takes a minute or two.

The lessons in notebooks/ need no download: they simulate their data or use the
CDNOW and donations datasets shipped with the `lifetimes` package. Dunnhumby's
"The Complete Journey" (case study 3) cannot be downloaded automatically; see
data/README.md.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
UCI_URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
EXPECTED_ROWS = 1_067_371
# SHA-256 of the CSV this script produced on 2026-11-29: byte-identical to the file the case studies were run on.
EXPECTED_SHA256 = "32569a66f3842a82b0d8c4d63b263c5d98a76bde5d1f65c6c01bf457e541d3a9"


def online_retail(force: bool = False) -> Path:
    target = RAW / "online_retail_II.csv"
    if target.exists() and not force:
        print(f"{target.relative_to(ROOT)} already exists (use --force to download again).")
        return target
    RAW.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {UCI_URL} ...")
    with urllib.request.urlopen(UCI_URL, timeout=300) as resp:
        blob = resp.read()
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        name = next(n for n in z.namelist() if n.lower().endswith(".xlsx"))
        print(f"Reading both yearly sheets of {name} ...")
        with z.open(name) as fh:
            sheets = pd.read_excel(fh, sheet_name=None, dtype={"Invoice": str, "StockCode": str})
    df = pd.concat(sheets.values(), ignore_index=True)
    df.to_csv(target, index=False)
    print(f"Wrote {len(df):,} rows to {target.relative_to(ROOT)}")
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    if digest == EXPECTED_SHA256:
        print("Checksum matches: this is exactly the file the case studies were executed on.")
    else:
        print(f"Warning: checksum {digest[:12]}... differs from the reference file "
              f"({len(df):,} rows, expected {EXPECTED_ROWS:,}); case-study numbers may differ slightly.")
    return target


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=["online-retail"])
    ap.add_argument("--force", action="store_true", help="download again even if the file exists")
    args = ap.parse_args()
    if args.dataset == "online-retail":
        online_retail(force=args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
