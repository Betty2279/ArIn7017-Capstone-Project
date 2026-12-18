import json
import random
from collections import Counter
from pathlib import Path

SRC_PATH = Path("data/processed/job_ner_amharic_verified.json")
OUT_DIR = Path("data/processed")
SEED = 42


def audit_bio(records: list[dict]) -> list[tuple]:
    errors = []
    for idx, rec in enumerate(records):
        rec_id = rec.get("id")
        if not rec.get("verified"):
            errors.append((idx, rec_id, "unverified"))
        tokens = rec.get("tokens", [])
        tags = rec.get("ner_tags", [])
        if len(tokens) != len(tags):
            errors.append((idx, rec_id, f"len_mismatch:{len(tokens)}!={len(tags)}"))
            continue
        for pos, tag in enumerate(tags):
            if tag.startswith("I-"):
                ent = tag[2:]
                prev = tags[pos - 1] if pos > 0 else "O"
                if prev not in (f"B-{ent}", f"I-{ent}"):
                    errors.append((idx, rec_id, f"bad_I_at_{pos}:{tag}_after_{prev}"))
    return errors


def bucket_record(rec: dict) -> str:
    tags = rec["ner_tags"]
    if any(t == "B-COMPANY" for t in tags):
        return "C"
    if any(t == "B-LOCATION" for t in tags):
        return "L"
    if any(t == "B-JOB_TITLE" for t in tags):
        return "J"
    return "O"


def count_spans(records: list[dict]) -> dict[str, int]:
    counts = Counter()
    for rec in records:
        for tag in rec["ner_tags"]:
            if tag.startswith("B-"):
                counts[tag[2:]] += 1
    return dict(counts)


def main() -> None:
    records = json.loads(SRC_PATH.read_text(encoding="utf-8"))
    errors = audit_bio(records)
    if errors:
        raise ValueError(f"Found {len(errors)} BIO errors: {errors[:10]}")

    rng = random.Random(SEED)
    groups: dict[str, list[dict]] = {}
    for rec in records:
        groups.setdefault(bucket_record(rec), []).append(rec)

    train, val, test = [], [], []
    for group in groups.values():
        rng.shuffle(group)
        n = len(group)
        n_test = max(1, round(n * 0.10))
        n_val = max(1, round(n * 0.10))
        test.extend(group[:n_test])
        val.extend(group[n_test : n_test + n_val])
        train.extend(group[n_test + n_val :])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, split in [("train", train), ("val", val), ("test", test)]:
        (OUT_DIR / f"{name}.json").write_text(
            json.dumps(split, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    ids_train = {r.get("id") for r in train if r.get("id") is not None}
    ids_val = {r.get("id") for r in val if r.get("id") is not None}
    ids_test = {r.get("id") for r in test if r.get("id") is not None}
    assert not (ids_train & ids_val), "Overlap between train and val IDs"
    assert not (ids_train & ids_test), "Overlap between train and test IDs"
    assert not (ids_val & ids_test), "Overlap between val and test IDs"

    labels = sorted({t for r in records for t in r["ner_tags"]})
    summary = {
        name: {"records": len(s), "spans": count_spans(s)}
        for name, s in [("train", train), ("val", val), ("test", test)]
    }
    print("BIO audit passed (0 errors). Labels:", labels)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main() 