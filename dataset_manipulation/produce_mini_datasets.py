"""
Create a miniature (or merged) version of the ASAP essay dataset.

Combines prompt files and grade files, keeping only ids that appear in both.
Produces two output files:
  - A TSV with Id, EssaySet, EssayText
  - A CSV with Id, EssaySet, Score (human scores)

Created by Ethan with assistance from Claude (Anthropic), February 2026.
"""

import pandas as pd
from pathlib import Path

# ── Configuration ──────────────────────────────────────────────────────────
K = 100  # number of examples to keep per essay set, or "all" to merge everything
# K = 'all'

SCRIPT_DIR = Path(__file__).resolve().parent

SOURCE_DIR = SCRIPT_DIR / ".." / "raw_data" / "asap-sas"  # folder containing the raw data files
DEST_DIR = SCRIPT_DIR / ".." / "data" / "toy_datasets"     # folder for toy dataset output
MERGED_DEST_DIR = SCRIPT_DIR / ".." / "data" / "merged_dataset"  # folder for merged output

# Input prompt files: (filename, separator, split label)
PROMPT_FILES = [
    ("train_rel_2.tsv", "\t", "train"),
    ("public_leaderboard_rel_2.tsv", "\t", "public_test"),
    ("private_leaderboard.tsv", "\t", "private_test"),
]

# Input grade files: (filename, separator, split label, score column name)
GRADE_FILES = [
    ("train_rel_2.tsv", "\t", "train", "Score1"),
    ("public_leaderboard_solution.csv", ",", "public_test", "essay_score"),
]

# ── Load prompt data ──────────────────────────────────────────────────────
prompt_frames = []
for filename, sep, split_label in PROMPT_FILES:
    path = SOURCE_DIR / filename
    if not path.exists():
        print(f"  [skip] {filename} not found")
        continue
    df = pd.read_csv(path, sep=sep)
    # Normalize column names to handle case differences
    col_map = {c.lower(): c for c in df.columns}
    df = df.rename(columns={col_map.get("id", "Id"): "Id",
                            col_map.get("essayset", "EssaySet"): "EssaySet",
                            col_map.get("essaytext", "EssayText"): "EssayText"})
    df = df[["Id", "EssaySet", "EssayText"]].copy()
    df["_split"] = split_label
    print(f"  [load prompts] {filename}: {len(df)} rows")
    prompt_frames.append(df)

if not prompt_frames:
    raise FileNotFoundError("No prompt files found. Check SOURCE_DIR and filenames.")

prompts = pd.concat(prompt_frames, ignore_index=True)

# ── Load grade data ────────────────────────────────────────────────────────
grade_frames = []
for filename, sep, split_label, score_col in GRADE_FILES:
    path = SOURCE_DIR / filename
    if not path.exists():
        print(f"  [skip] {filename} not found")
        continue
    df = pd.read_csv(path, sep=sep)
    # Normalize column names
    col_map = {c.lower(): c for c in df.columns}
    id_col = col_map.get("id", "Id")
    essay_set_col = col_map.get("essayset", col_map.get("essay_set", "EssaySet"))
    df = df.rename(columns={id_col: "Id", essay_set_col: "EssaySet", score_col: "Score"})
    df = df[["Id", "EssaySet", "Score"]].copy()
    df["_split"] = split_label
    print(f"  [load grades]  {filename}: {len(df)} rows")
    grade_frames.append(df)

if not grade_frames:
    raise FileNotFoundError("No grade files found. Check SOURCE_DIR and filenames.")

grades = pd.concat(grade_frames, ignore_index=True)

# ── Determine which ids are in both prompt and grade files ─────────────────
prompt_ids = set(prompts["Id"])
grade_ids = set(grades["Id"])
common_ids = prompt_ids & grade_ids

# ── Report excluded ids ───────────────────────────────────────────────────

def compress_id_ranges(rows):
    """Compress contiguous ids with the same (EssaySet, split, reason) into ranges."""
    if rows.empty:
        return []
    rows = rows.sort_values("Id")
    ranges = []
    prev_id = prev_es = prev_split = prev_reason = None
    start_id = None
    for _, row in rows.iterrows():
        key = (row["EssaySet"], row["_split"], row["_reason"])
        if prev_id is not None and row["Id"] == prev_id + 1 and key == (prev_es, prev_split, prev_reason):
            prev_id = row["Id"]
        else:
            if start_id is not None:
                ranges.append((start_id, prev_id, prev_es, prev_split, prev_reason))
            start_id = row["Id"]
            prev_id = row["Id"]
            prev_es, prev_split, prev_reason = key
    if start_id is not None:
        ranges.append((start_id, prev_id, prev_es, prev_split, prev_reason))
    return ranges

# When K is not "all", restrict to ids that would fall in the first K per essay set
if K != "all":
    prompts_sorted = prompts.sort_values("Id")
    candidate_ids = set(prompts_sorted.groupby("EssaySet").head(K)["Id"])
    # Also include grade-only ids that fall within the id range of each essay set's first K
    essay_set_ranges = prompts_sorted.groupby("EssaySet").head(K).groupby("EssaySet")["Id"].agg(["min", "max"])
    for es, (lo, hi) in essay_set_ranges.iterrows():
        candidate_ids |= set(grades[(grades["EssaySet"] == es) & (grades["Id"] >= lo) & (grades["Id"] <= hi)]["Id"])
else:
    candidate_ids = prompt_ids | grade_ids

missing_grades = (prompt_ids - grade_ids) & candidate_ids
missing_prompts = (grade_ids - prompt_ids) & candidate_ids

if missing_grades or missing_prompts:
    print(f"\n  === Exclusion Report ===")
    excluded_rows = []

    if missing_grades:
        df = prompts[prompts["Id"].isin(missing_grades)][["Id", "EssaySet", "_split"]].copy()
        df["_reason"] = "missing grade"
        excluded_rows.append(df)

    if missing_prompts:
        df = grades[grades["Id"].isin(missing_prompts)][["Id", "EssaySet", "_split"]].copy()
        df["_reason"] = "missing prompt"
        excluded_rows.append(df)

    all_excluded = pd.concat(excluded_rows, ignore_index=True)
    total_excluded = len(all_excluded["Id"].unique())
    ranges = compress_id_ranges(all_excluded)
    print(f"\n  Excluded ids ({total_excluded} total):")
    for start, end, es, split, reason in ranges:
        if start == end:
            print(f"    Id {start:>6}       EssaySet {es}  ({split}, {reason})")
        else:
            print(f"    Id {start:>6}-{end:<6}  EssaySet {es}  ({split}, {reason})")
else:
    print(f"\n  No excluded ids — all ids appear in both prompt and grade files.")

# ── Filter to common ids ──────────────────────────────────────────────────
prompts = prompts[prompts["Id"].isin(common_ids)].copy()
grades = grades[grades["Id"].isin(common_ids)].copy()

print(f"\n  Total usable rows: {len(prompts)}")

# ── Select rows and determine output paths ─────────────────────────────────
if K == "all":
    selected_prompts = prompts.sort_values("Id").reset_index(drop=True)
    selected_grades = grades[grades["Id"].isin(selected_prompts["Id"])].sort_values("Id").reset_index(drop=True)
    dest_dir = MERGED_DEST_DIR
    text_filename = "merged_dataset.tsv"
    score_filename = "merged_dataset_human_scores.csv"
else:
    prompts_sorted = prompts.sort_values("Id")
    selected_prompts = prompts_sorted.groupby("EssaySet").head(K).sort_values("Id").reset_index(drop=True)
    selected_grades = grades[grades["Id"].isin(selected_prompts["Id"])].sort_values("Id").reset_index(drop=True)
    dest_dir = DEST_DIR
    text_filename = f"toy_dataset_{K}.tsv"
    score_filename = f"toy_dataset_{K}_human_scores.csv"

# ── Summary ────────────────────────────────────────────────────────────────
essay_sets = sorted(selected_prompts["EssaySet"].unique())
print(f"\n  Essay sets found: {essay_sets}")
for es in essay_sets:
    n = (selected_prompts["EssaySet"] == es).sum()
    print(f"    EssaySet {es}: {n} rows")
print(f"\n  Output dataset total: {len(selected_prompts)} rows")

# ── Write output ───────────────────────────────────────────────────────────
dest_dir.mkdir(parents=True, exist_ok=True)

text_path = dest_dir / text_filename
selected_prompts.to_csv(text_path, sep="\t", index=False, columns=["Id", "EssaySet", "EssayText"])
print(f"  Written to {text_path}")

score_path = dest_dir / score_filename
selected_grades.to_csv(score_path, index=False, columns=["Id", "EssaySet", "Score"])
print(f"  Written to {score_path}")