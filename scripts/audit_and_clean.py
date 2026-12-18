import json
from pathlib import Path

DATA_PATH = Path("data/processed/job_ner_amharic.json")
BACKUP_PATH = Path("data/processed/job_ner_amharic.schema_clean.bak.json")

HEADER_STOP_TOKENS = {
    "Job", "Company", "Description",
    "የስራ", "የስራው", "የተፈላጊ", "የአመልካቾች",
    "ደሞዝ", "ደምወዝ", "ብዛት", "ስልክ", "አድራሻ", "#"
}

NOISE_TITLE_TOKENS = {
    "/", "(", ")", "&", "1.", "2.", "3.",
    "የስራው", "መጠሪያ", ":", "ቤተሰቦች፣", "ፍሪላንስ"
}

NON_GEO_LOCATIONS = {"የርቀት", "ባሉበት"}


def repair_bio_sequence(tags: list[str], tokens: list[str]) -> int:
    """Fix invalid BIO transitions and strip tags landing on obvious field labels."""
    fixes = 0
    prev_type = None

    for i, tag in enumerate(tags):
        tok = tokens[i]
        if tag != "O" and tok in HEADER_STOP_TOKENS:
            tags[i] = "O"
            fixes += 1
            prev_type = None
            continue

        if tag == "O":
            prev_type = None
            continue

        prefix, etype = tag.split("-", 1)
        if prefix == "I" and prev_type != etype:
            tags[i] = f"B-{etype}"
            fixes += 1
        elif prefix == "B" and prev_type == etype:
            tags[i] = f"I-{etype}"
            fixes += 1

        prev_type = etype

    return fixes


def has_structured_header(tokens: list[str]) -> bool:
    """Accept Job Title : or የስራው መጠሪያ : near the start of the post."""
    n = len(tokens)
    for i in range(min(n - 2, 18)):
        if tokens[i:i + 3] == ["Job", "Title", ":"] or tokens[i:i + 3] == ["የስራው", "መጠሪያ", ":"]:
            return True
    return False


def looks_clean_for_auto_verify(rec: dict) -> bool:
    tokens = rec["tokens"]
    tags = rec["ner_tags"]

    if not has_structured_header(tokens):
        return False

    non_o = [(i, tokens[i], tags[i]) for i in range(len(tokens)) if tags[i] != "O"]
    if not non_o:
        return False

    job_tokens = [tok for _, tok, t in non_o if t.endswith("JOB_TITLE")]
    if not job_tokens:
        return False

    # Keep records with slashes/parens/lists or greeting/leak tokens for manual review
    if any(tok in NOISE_TITLE_TOKENS for tok in job_tokens):
        return False

    # Keep remote/non-geographic location tags for manual check
    if any(tok in NON_GEO_LOCATIONS for _, tok, t in non_o if t.endswith("LOCATION")):
        return False

    return True


def main() -> None:
    records = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    if not BACKUP_PATH.exists():
        BACKUP_PATH.write_text(
            json.dumps(records, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    total_fixes = 0
    auto_verified = 0
    needs_review_indices = []

    for idx, rec in enumerate(records):
        fixes = repair_bio_sequence(rec["ner_tags"], rec["tokens"])
        total_fixes += fixes

        if not rec.get("verified") and looks_clean_for_auto_verify(rec):
            rec["verified"] = True
            auto_verified += 1

        if not rec.get("verified"):
            needs_review_indices.append(idx)

    DATA_PATH.write_text(
        json.dumps(records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Repaired BIO/header tag glitches: {total_fixes}")
    print(f"Newly auto-verified clean structured records: {auto_verified}")
    print(f"Remaining unverified count: {len(needs_review_indices)}")
    print(f"First 20 unverified indices: {needs_review_indices[:20]}")


if __name__ == "__main__":
    main()