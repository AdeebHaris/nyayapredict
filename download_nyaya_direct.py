"""
NyayaPredict — Resilient Direct Downloader with Live Progress
Downloads specific dataset zip files with visible speed and byte-level progress.
"""

import os
import sys
import time
import zipfile
import requests
import pandas as pd
from dotenv import load_dotenv

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
load_dotenv("E:/Internship/capstone/.env")

HF_TOKEN = os.getenv("HF_TOKEN")
DATA_RAW_DIR = "NyayaPredict/data/raw"
EXTRACT_DIR = os.path.join(DATA_RAW_DIR, "nyaya_extracted")
os.makedirs(DATA_RAW_DIR, exist_ok=True)
os.makedirs(EXTRACT_DIR, exist_ok=True)

REPO_ID = "L-NLProc/NyayaAnumana-Classification-Data"

# Target files to download (dev & test sets give ~750MB of real cases)
FILES_TO_DOWNLOAD = [
    {
        "hf_path": "dev/binary/binary_dev.zip",
        "local_name": "binary_dev.zip",
        "description": "Supreme Court & High Court Binary Outcome Cases (Dev Set)"
    },
    {
        "hf_path": "test/2020_2024_single.zip",
        "local_name": "test_2020_2024_single.zip",
        "description": "Recent 2020-2024 Court Judgments"
    }
]


def download_file_with_progress(url, dest_path, headers):
    """Download a file with real-time byte progress and speed reporting."""
    print(f"Connecting to: {url} ...")
    response = requests.get(url, headers=headers, stream=True, timeout=30)
    response.raise_for_status()

    total_size = int(response.headers.get('content-length', 0))
    total_size_mb = total_size / (1024 * 1024)
    print(f"File size: {total_size_mb:.2f} MB")

    downloaded = 0
    chunk_size = 1024 * 1024  # 1 MB chunks
    start_time = time.time()
    last_print = start_time

    with open(dest_path, 'wb') as f:
        for chunk in response.iter_content(chunk_size=chunk_size):
            if chunk:
                f.write(chunk)
                downloaded += len(chunk)
                now = time.time()
                
                # Print progress update every 1 second
                if now - last_print >= 1.0 or downloaded == total_size:
                    elapsed = now - start_time
                    speed_mb = (downloaded / (1024 * 1024)) / max(elapsed, 0.001)
                    percent = (downloaded / total_size) * 100 if total_size > 0 else 0
                    down_mb = downloaded / (1024 * 1024)
                    print(f"[{percent:5.1f}%] {down_mb:6.1f} / {total_size_mb:6.1f} MB | Speed: {speed_mb:5.2f} MB/s | Elapsed: {elapsed:4.0f}s", flush=True)
                    last_print = now

    print(f"\nDownload completed: {dest_path}")


def process_zip_files():
    """Download and extract all target zip files."""
    headers = {"Authorization": f"Bearer {HF_TOKEN}"} if HF_TOKEN else {}

    all_dfs = []

    for item in FILES_TO_DOWNLOAD:
        url = f"https://huggingface.co/datasets/{REPO_ID}/resolve/main/{item['hf_path']}"
        local_path = os.path.join(DATA_RAW_DIR, item["local_name"])

        print(f"\n{'='*65}")
        print(f"  Target: {item['description']}")
        print(f"  File  : {item['local_name']}")
        print(f"{'='*65}")

        if not os.path.exists(local_path) or os.path.getsize(local_path) < 1000:
            download_file_with_progress(url, local_path, headers)
        else:
            print(f"[Cache] File already exists ({os.path.getsize(local_path) / (1024*1024):.2f} MB). Skipping download.")

        # Extract
        sub_extract = os.path.join(EXTRACT_DIR, item["local_name"].replace(".zip", ""))
        os.makedirs(sub_extract, exist_ok=True)
        print(f"\nExtracting to: {sub_extract} ...")
        with zipfile.ZipFile(local_path, 'r') as zf:
            file_list = zf.namelist()
            print(f"Found {len(file_list)} files inside zip.")
            zf.extractall(sub_extract)

        # Parse extracted JSON/CSV files
        print("Parsing extracted documents ...")
        for root, _, files in os.walk(sub_extract):
            for fname in files:
                fpath = os.path.join(root, fname)
                try:
                    if fname.endswith(".json") or fname.endswith(".jsonl"):
                        df = pd.read_json(fpath, lines=True if fname.endswith(".jsonl") else False)
                    elif fname.endswith(".csv"):
                        df = pd.read_csv(fpath, encoding='utf-8', errors='replace')
                    elif fname.endswith(".parquet"):
                        df = pd.read_parquet(fpath)
                    else:
                        continue
                    
                    df["source_split"] = item["local_name"]
                    all_dfs.append(df)
                    print(f"  Loaded '{fname}': {len(df):,} records | Columns: {list(df.columns)[:6]}")
                except Exception as e:
                    # Some files might be individual json objects per case
                    try:
                        import json
                        with open(fpath, 'r', encoding='utf-8', errors='replace') as jf:
                            data = json.load(jf)
                            if isinstance(data, dict):
                                df = pd.DataFrame([data])
                            elif isinstance(data, list):
                                df = pd.DataFrame(data)
                            df["source_split"] = item["local_name"]
                            all_dfs.append(df)
                    except Exception as e2:
                        pass

    if all_dfs:
        combined_df = pd.concat(all_dfs, ignore_index=True)
        out_csv = os.path.join(DATA_RAW_DIR, "nyaya_real_cases.csv")
        combined_df.to_csv(out_csv, index=False, encoding='utf-8')
        print(f"\n{'='*65}")
        print(f"  [SUCCESS] Combined Dataset Created!")
        print(f"  Total Records: {len(combined_df):,}")
        print(f"  Saved to     : {out_csv}")
        print(f"  Columns      : {list(combined_df.columns)}")
        print(f"{'='*65}")
        print("\nSample Preview:")
        print(combined_df.head(3).to_string(max_colwidth=100))
    else:
        print("\nNo structured records parsed yet. Inspecting extracted folder...")


if __name__ == "__main__":
    process_zip_files()
