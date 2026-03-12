"""
Split merged_dataset.tsv into one file per EssaySet.

Reads data/merged_dataset/merged_dataset.tsv and writes 10 TSV files
(one per EssaySet) to data/split_datasets/. The EssaySet column is
excluded from the output files.

Created by Ethan with assistance from Claude (Anthropic), March 2026.
"""

import pandas as pd
from pathlib import Path

# ── Configuration ──────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
SOURCE_FILE = SCRIPT_DIR / ".." / "data" / "merged_dataset" / "merged_dataset.tsv"
DEST_DIR    = SCRIPT_DIR / ".." / "data" / "split_datasets"

# ── Load data ──────────────────────────────────────────────────────────────
df = pd.read_csv(SOURCE_FILE, sep="\t")
print(f"  Loaded {len(df)} rows from {SOURCE_FILE.name}")

# ── Split and write ────────────────────────────────────────────────────────
DEST_DIR.mkdir(parents=True, exist_ok=True)

for essay_set, group in df.groupby("EssaySet"):
    out_path = DEST_DIR / f"essay_set_{essay_set}.tsv"
    group[["Id", "EssayText"]].to_csv(out_path, sep="\t", index=False)
    print(f"  EssaySet {essay_set:>2}: {len(group):>5} rows -> {out_path.name}")

print(f"\n  Done. {df['EssaySet'].nunique()} files written to {DEST_DIR}")
