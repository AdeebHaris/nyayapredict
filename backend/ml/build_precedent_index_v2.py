import os
import pickle
import numpy as np 
import pandas as pd
import faiss
from pathlib import Path
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR = BASE_DIR / "ml" / "saved_models" / "precedents"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

NLP_PARQUET = DATA_DIR / "real_indian_judgments_nlp.parquet"
TABULAR_PARQUET = DATA_DIR / "real_indian_cases_tabular.parquet"
INDEX_PATH = OUTPUT_DIR / "precedent_index_v2.faiss"
META_PATH = OUTPUT_DIR / "precedent_metadata_v2.pkl"


print("[1/5] Loading NLP parquet (50k cases)...")
nlp_df = pd.read_parquet(NLP_PARQUET, columns=[
    "case_id", "court", "category", "outcome_label", "text_snippet", "full_text"
])
print(f"      Loaded {len(nlp_df):,} NLP records.")

print("[2/5] Loading tabular parquet (220k cases) for metadata join...")
tab_df = pd.read_parquet(TABULAR_PARQUET, columns=[
    "case_id", "bench_type", "filing_year", "decision_year",
    "duration_years", "statutes_invoked", "outcome_desc", "petitioner_type"
])
print(f"      Loaded {len(tab_df):,} tabular records.")

print("[3/5] Merging on case_id...")
df = nlp_df.merge(tab_df, on="case_id", how="left")

# Quality filter
df = df[df["text_snippet"].notna() & (df["text_snippet"].str.len() > 60)]
df = df.reset_index(drop=True)
print(f"      {len(df):,} valid cases after quality filter.")

# Fill defaults
df["statutes_invoked"] = df["statutes_invoked"].fillna("N/A")
df["outcome_desc"] = df["outcome_desc"].fillna("Outcome Not Recorded")
df["bench_type"] = df["bench_type"].fillna("Unknown Bench")
df["duration_years"] = df["duration_years"].fillna(0.0)
df["filing_year"] = df["filing_year"].fillna(0).astype(int)
df["decision_year"] = df["decision_year"].fillna(0).astype(int)

# --- HEAD + TAIL + METADATA EMBEDDING FUNCTION (512-Token Capacity) ---
def build_embed_text(row):
    full = str(row.get("full_text", "")) if pd.notna(row.get("full_text")) else str(row.get("text_snippet", ""))
    full = " ".join(full.split())  # normalize whitespace
    
    if len(full) > 1800:
        head = full[:1000]
        tail = full[-1000:]
        content = f"Facts: {head} | Operative Decision: {tail}"
    else:
        content = f"Facts & Ratio: {full}"
    
    return f"Court: {row['court']} | Category: {row['category']} | Statutes: {row['statutes_invoked']} | {content}"

embed_texts = df.apply(build_embed_text, axis=1).tolist()
print(f"      Sample embedded text length: {len(embed_texts[0])} chars")
print(f"      Sample embedded text:\n      >>> {embed_texts[0][:220]}...")

print("[4/5] Encoding with all-MiniLM-L6-v2 (Max Sequence Length: 512 tokens)...")
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
model.max_seq_length = 512  # Enable maximum 512 token capacity

embeddings = model.encode(
    embed_texts,
    batch_size=128,
    show_progress_bar=True,
    normalize_embeddings=True,
    convert_to_numpy=True
)

print(f"     Embeddings shape: {embeddings.shape}")

print("[5/5] Building FAISS IndexFlatIP and saving V2 index...")
dim = embeddings.shape[1]  
index = faiss.IndexFlatIP(dim)
index.add(embeddings.astype(np.float32))

faiss.write_index(index, str(INDEX_PATH))
print(f"     ✓ FAISS index saved to {INDEX_PATH}")

metadata = []
for _, row in df.iterrows():
    metadata.append({
        "case_id": row["case_id"],
        "court": row["court"],
        "category": row["category"],
        "bench_type": row["bench_type"],
        "snippet": str(row["text_snippet"])[:600],
        "full_ratio": str(row["full_text"])[:2500] if pd.notna(row.get("full_text")) else str(row["text_snippet"])[:600],
        "outcome_label": int(row["outcome_label"]),
        "outcome_desc": row["outcome_desc"],
        "duration_years": float(row["duration_years"]),
        "filing_year": int(row["filing_year"]),
        "decision_year": int(row["decision_year"]),
        "statutes": row["statutes_invoked"],
    })

with open(META_PATH, "wb") as f:
    pickle.dump(metadata, f)

print(f"✓ Saved metadata pickle -> {META_PATH} ({len(metadata):,} records)")
print("\n✅ Head + Tail + Metadata Precedent Index V2 built successfully!")
