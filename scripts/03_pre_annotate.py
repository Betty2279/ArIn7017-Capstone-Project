import json
import re
from pathlib import Path
import pandas as pd

try:
    from amseg.amharicSegmenter import AmharicSegmenter
    segmenter = AmharicSegmenter(sent_punct=[], word_punct=[])
    tokenize = segmenter.amharic_tokenizer
except ImportError:
    tokenize = lambda text: re.findall(r"[\u1200-\u137F]+|[A-Za-z0-9_@.-]+|[^\s]", text)

LOCATION_GAZETTEER = {
    "አዲስ", "አበባ", "በአዲስ", "አዳማ", "በአዳማ", "ሀዋሳ", "በሀዋሳ",
    "ባህር", "ዳር", "መቀሌ", "ድሬዳዋ", "ጅማ", "ጎንደር", "ደሴ", "ቢሾፍቱ",
    "ሻሸመኔ", "አርባ", "ምንጭ", "ቦሌ", "ካዛንቺስ", "ሜክሲኮ", "ፒያሳ",
    "ሳርቤት", "ቄራ", "ጎፋ"
}

STOP_TOKENS = {
    "Company", "Job", "Type", "Description", "Salary", "Location", "Deadline",
    "የስራው", "አይነት", "ቦታ", "ዝርዝር", "አድራሻ", "የስራ", "መደብ", "መስፈርት",
    "ደመወዝ", "ድርጅት", "አሰሪ", "።", "፣", "፤", "|", "[", "]", "\n"
}

GENERIC_EMPLOYERS = {
    ("የግል", "አሰሪ"),
    ("የግለሰብ", "ቤት"),
}

def apply_span(tags: list[str], start: int, end: int, label: str) -> None:
    for idx in range(start, end + 1):
        tags[idx] = f"B-{label}" if idx == start else f"I-{label}"

def tag_labeled_field(tokens: list[str], tags: list[str], label_words: tuple[str, ...], entity_label: str) -> None:
    n = len(tokens)
    m = len(label_words)
    for i in range(n - m):
        if tuple(tokens[i:i + m]) == label_words:
            j = i + m
            if j < n and tokens[j] == ":":
                j += 1
            start = j
            while j < n and tokens[j] not in STOP_TOKENS:
                # Trim trailing bracketed badge like "[ Verified Company ✅ ]"
                if j + 1 < n and tokens[j] == "(" and tokens[j + 1] in ("ወንድ", "ሴት"):
                    break
                j += 1
            end = j - 1
            # Trim trailing punctuation or stray colons
            while end >= start and tokens[end] in (":", "-", "–", "—", ","):
                end -= 1
            if end >= start:
                span_tuple = tuple(tokens[start:end + 1])
                if entity_label == "COMPANY" and span_tuple in GENERIC_EMPLOYERS:
                    continue
                apply_span(tags, start, end, entity_label)

def weak_tag_tokens(tokens: list[str]) -> list[str]:
    tags = ["O"] * len(tokens)
    n = len(tokens)

    # 1. Location gazetteer
    for i, tok in enumerate(tokens):
        if tok in LOCATION_GAZETTEER:
            if i > 0 and tags[i - 1] in ("B-LOCATION", "I-LOCATION"):
                tags[i] = "I-LOCATION"
            else:
                tags[i] = "B-LOCATION"

    # 2. Structured Afriwork headers
    tag_labeled_field(tokens, tags, ("Job", "Title"), "JOB_TITLE")
    tag_labeled_field(tokens, tags, ("Company",), "COMPANY")

    # 3. Fallback Amharic cues when English headers are absent
    for i in range(n):
        window = " ".join(tokens[max(0, i - 3):i + 1])
        if any(cue in window for cue in ["የስራ መደብ", "ክፍት የስራ"]) and tokens[i] == ":":
            start = i + 1
            end = start
            while end < n and tokens[end] not in STOP_TOKENS and (end - start) < 4:
                end += 1
            end -= 1
            if end >= start and all(tags[k] == "O" for k in range(start, end + 1)):
                apply_span(tags, start, end, "JOB_TITLE")

        elif any(cue in window for cue in ["ድርጅት", "አሰሪ"]) and tokens[i] == ":":
            start = i + 1
            end = start
            while end < n and tokens[end] not in STOP_TOKENS and (end - start) < 4:
                end += 1
            end -= 1
            if end >= start:
                span_tuple = tuple(tokens[start:end + 1])
                if span_tuple not in GENERIC_EMPLOYERS and all(tags[k] == "O" for k in range(start, end + 1)):
                    apply_span(tags, start, end, "COMPANY")

    return tags

def update_preannotated_dataset(input_csv: str, output_json: str) -> None:
    df = pd.read_csv(input_csv)
    existing_by_id: dict[int, dict] = {}
    out_path = Path(output_json)

    if out_path.exists():
        with open(out_path, "r", encoding="utf-8") as f:
            existing_data = json.load(f)
        for rec in existing_data:
            if "id" in rec:
                existing_by_id[int(rec["id"])] = rec

    dataset = []
    kept_verified = 0
    retagged_unverified = 0

    for idx, row in df.iterrows():
        rec_id = int(row.get("msg_id", idx))
        prev = existing_by_id.get(rec_id)

        if prev and prev.get("verified") is True:
            dataset.append(prev)
            kept_verified += 1
            continue

        text = str(row.get("clean_text", "")).strip()
        tokens = tokenize(text)
        if len(tokens) < 5:
            continue

        tags = weak_tag_tokens(tokens)
        dataset.append({
            "id": rec_id,
            "channel": str(row.get("channel", "")),
            "date": str(row.get("date", "")),
            "tokens": tokens,
            "ner_tags": tags,
            "verified": False
        })
        retagged_unverified += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)

    print(f"Saved {len(dataset)} posts -> {output_json}")
    print(f"Kept verified untouched: {kept_verified} | Re-tagged unverified: {retagged_unverified}")

if __name__ == "__main__":
    update_preannotated_dataset(
        input_csv="data/processed/amharic_jobs_anonymized.csv",
        output_json="data/processed/job_ner_amharic.json"
    )