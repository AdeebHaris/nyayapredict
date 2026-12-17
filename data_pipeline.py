"""
NyayaPredict — Robust Dataset Download Pipeline
Handles large HuggingFace datasets with retry logic, streaming,
and checkpoint saving to resume from partial downloads.
"""

import os
import sys
import time
import glob
import pandas as pd
from dotenv import load_dotenv

# Fix Windows terminal UTF-8 encoding
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# Load HF token before importing datasets
load_dotenv("E:/Internship/capstone/.env")

from datasets import load_dataset
from huggingface_hub import login

# Authenticate with HF
token = os.getenv("HF_TOKEN")
if token:
    login(token=token, add_to_git_credential=False)
    print(f"[Auth] Logged in with token: {token[:8]}...")

DATA_RAW_DIR   = "NyayaPredict/data/raw"
DATA_PROCESSED = "NyayaPredict/data/processed"
os.makedirs(DATA_RAW_DIR,   exist_ok=True)
os.makedirs(DATA_PROCESSED, exist_ok=True)


CHUNK_SIZE  = 5_000     # rows saved per checkpoint flush
MAX_ROWS    = 100_000   # cap for initial exploration (set None for full 700k)
MAX_RETRIES = 5
RETRY_DELAY = 10        # seconds between retries


def stream_with_retry(dataset_id, split="train", config=None, max_rows=MAX_ROWS):
    """
    Stream rows from a HuggingFace dataset with automatic retry on connection drops.
    Saves checkpoints every CHUNK_SIZE rows so we can resume.
    """
    fname_base = dataset_id.replace("/", "_")
    out_path   = os.path.join(DATA_RAW_DIR, f"{fname_base}_{split}.csv")

    # Resume from checkpoint if it exists
    start_idx = 0
    existing_df = None
    if os.path.exists(out_path):
        existing_df = pd.read_csv(out_path)
        start_idx   = len(existing_df)
        print(f"  [Resume] Found {start_idx:,} rows already saved. Continuing from row {start_idx} ...")

    rows       = []
    total_rows = start_idx
    attempt    = 0

    while attempt < MAX_RETRIES:
        try:
            print(f"  [Stream] Connecting to '{dataset_id}' (attempt {attempt + 1}/{MAX_RETRIES}) ...")
            kwargs = {"streaming": True}
            if config:
                kwargs["name"] = config
            ds = load_dataset(dataset_id, **kwargs)
            stream = ds[split]

            # Skip already-downloaded rows
            skipped = 0
            for i, row in enumerate(stream):
                if skipped < start_idx:
                    skipped += 1
                    continue

                rows.append(row)
                total_rows += 1

                # Flush checkpoint every CHUNK_SIZE rows
                if len(rows) >= CHUNK_SIZE:
                    chunk_df = pd.DataFrame(rows)
                    if existing_df is not None:
                        chunk_df = pd.concat([existing_df, chunk_df], ignore_index=True)
                        existing_df = None  # only prepend once
                    chunk_df.to_csv(out_path, index=False, encoding='utf-8')
                    start_idx  = total_rows
                    rows       = []
                    print(f"  [Checkpoint] Saved {total_rows:,} rows -> {out_path}")

                if max_rows and total_rows >= max_rows:
                    print(f"  [Limit] Reached MAX_ROWS={max_rows:,}. Stopping.")
                    break

            # Save remaining rows
            if rows:
                chunk_df = pd.DataFrame(rows)
                if existing_df is not None:
                    chunk_df = pd.concat([existing_df, chunk_df], ignore_index=True)
                chunk_df.to_csv(out_path, index=False, encoding='utf-8')
                print(f"  [Done] Total rows saved: {total_rows:,} -> {out_path}")

            return pd.read_csv(out_path)

        except Exception as e:
            attempt += 1
            print(f"\n  [Error] Connection dropped: {str(e)[:120]}")
            if attempt < MAX_RETRIES:
                wait = RETRY_DELAY * attempt
                print(f"  [Retry] Waiting {wait}s before retry {attempt + 1}/{MAX_RETRIES}...")
                # Save whatever we have so far before retrying
                if rows:
                    chunk_df = pd.DataFrame(rows)
                    if existing_df is not None:
                        chunk_df = pd.concat([existing_df, chunk_df], ignore_index=True)
                        existing_df = None
                    chunk_df.to_csv(out_path, index=False)
                    start_idx   = total_rows
                    rows        = []
                    print(f"  [Checkpoint] Saved {total_rows:,} rows before retry.")
                time.sleep(wait)
            else:
                print(f"  [Failed] Max retries reached for '{dataset_id}'.")
                if os.path.exists(out_path):
                    return pd.read_csv(out_path)
                return None


def explore_df(df, name):
    """Print schema and sample rows from a DataFrame."""
    print(f"\n{'='*65}")
    print(f"  {name}")
    print(f"{'='*65}")
    print(f"  Shape   : {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"  Columns : {list(df.columns)}")
    print(f"\n  Sample (first 5 rows):")
    print(df.head(5).to_string(max_colwidth=100))
    print(f"\n  Null counts:")
    print(df.isnull().sum().to_string())


def download_nyaya_anumana_snapshot():
    """
    Download NyayaAnumana using snapshot_download — handles zip files
    with built-in resume support. Much more reliable than streaming.
    """
    from huggingface_hub import snapshot_download

    out_path = os.path.join(DATA_RAW_DIR, "L-NLProc_NyayaAnumana-Classification-Data_train.csv")
    if os.path.exists(out_path):
        df = pd.read_csv(out_path, encoding='utf-8')
        print(f"  [Cache] Loaded {len(df):,} rows from existing file.")
        return df

    print("  [Download] Fetching NyayaAnumana repo (parquet/zip files) ...")
    print("  [Info] This downloads the full dataset — may take a few minutes.")

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            local_dir = snapshot_download(
                repo_id="L-NLProc/NyayaAnumana-Classification-Data",
                repo_type="dataset",
                local_dir=os.path.join(DATA_RAW_DIR, "nyaya_snapshot"),
                ignore_patterns=["*.md", "*.txt", "*dev*", "*test*"],  # train only
            )
            print(f"  [Downloaded] Snapshot saved to: {local_dir}")

            # Find all parquet or csv files in snapshot
            parquet_files = glob.glob(os.path.join(local_dir, "**", "*.parquet"), recursive=True)
            csv_files     = glob.glob(os.path.join(local_dir, "**", "*.csv"),     recursive=True)

            if parquet_files:
                print(f"  [Load] Reading {len(parquet_files)} parquet file(s) ...")
                dfs = [pd.read_parquet(f) for f in parquet_files]
            elif csv_files:
                print(f"  [Load] Reading {len(csv_files)} CSV file(s) ...")
                dfs = [pd.read_csv(f, encoding='utf-8', errors='replace') for f in csv_files]
            else:
                print(f"  [Error] No parquet/csv files found in snapshot: {local_dir}")
                print(f"  [Files] {os.listdir(local_dir)}")
                return None

            df = pd.concat(dfs, ignore_index=True)
            if MAX_ROWS:
                df = df.head(MAX_ROWS)
            df.to_csv(out_path, index=False, encoding='utf-8')
            print(f"  [Saved] {len(df):,} rows -> {out_path}")
            return df

        except Exception as e:
            print(f"  [Error] Attempt {attempt}/{MAX_RETRIES}: {str(e)[:150]}")
            if attempt < MAX_RETRIES:
                wait = RETRY_DELAY * attempt
                print(f"  [Retry] Waiting {wait}s ...")
                time.sleep(wait)

    print("  [Failed] Could not download NyayaAnumana after all retries.")
    return None


if __name__ == "__main__":
    print("=" * 65)
    print("  NyayaPredict - Dataset Download (Snapshot + Retry)")
    print("=" * 65)

    # Step 1: NyayaAnumana via snapshot_download (handles zip files properly)
    print("\n[Step 1] NyayaAnumana Classification Data (snapshot download) ...")
    nyaya_df = download_nyaya_anumana_snapshot()
    if nyaya_df is not None:
        explore_df(nyaya_df, "NyayaAnumana - Indian Court Judgment Outcomes")

    # Step 2: Structured cases (duration features, streaming OK for this one)
    print("\n[Step 2] Structured Indian Court Cases (Duration Data) ...")
    struct_df = stream_with_retry(
        "maheshCoder/indian_court_cases",
        split="train",
        max_rows=50_000
    )
    if struct_df is not None:
        explore_df(struct_df, "Indian Court Cases - Structured Metadata")

    print("\n" + "=" * 65)
    print("  [Done] Download pipeline complete.")
    print(f"  Files in: {os.path.abspath(DATA_RAW_DIR)}")
    print("=" * 65)
