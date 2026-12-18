import json
from pathlib import Path

JSON_PATH = Path("data/processed/job_ner_amharic.json")

def show_record(idx: int, rec: dict) -> None:
    tokens = rec["tokens"]
    tags = rec["ner_tags"]
    print("=" * 60)
    print(f"Index {idx} | ID: {rec.get('id')} | Date: {rec.get('date')} | Verified: {rec.get('verified')}")
    print("Preview:", " ".join(tokens[:30]))
    print("\nCurrent non-O tags:")
    found = False
    for i, (tok, tag) in enumerate(zip(tokens, tags)):
        if tag != "O":
            found = True
            start = max(0, i - 2)
            end = min(len(tokens), i + 3)
            ctx = " ".join(
                f"[{t}]" if j == i else t
                for j, t in enumerate(tokens[start:end], start=start)
            )
            print(f"  pos {i:3d}: {tok:<18} -> {tag:<14} | context: {ctx}")
    if not found:
        print("  (none)")

def edit_span(tokens: list[str], tags: list[str]) -> None:
    print("\nSpan format: <start_idx> <end_idx> <ENTITY_TYPE_OR_O>")
    print("Example: '3 6 JOB_TITLE' (tags indices 3..6 as B-..., I-...) or '178 184 O'")
    raw = input("Enter span (or press Enter to cancel): ").strip()
    if not raw:
        return
    parts = raw.split()
    if len(parts) != 3:
        print("Invalid format. Expected: start end LABEL")
        return
    s, e, label = int(parts[0]), int(parts[1]), parts[2].upper()
    if s < 0 or e >= len(tokens) or s > e:
        print("Index out of range.")
        return
    if label == "O":
        for i in range(s, e + 1):
            tags[i] = "O"
    elif label in ("JOB_TITLE", "COMPANY", "LOCATION"):
        for i in range(s, e + 1):
            tags[i] = f"B-{label}" if i == s else f"I-{label}"
    else:
        print("Unknown label. Use JOB_TITLE, COMPANY, LOCATION, or O.")
        return
    print("Updated range.")

def run_review() -> None:
    with open(JSON_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    verified_count = sum(1 for r in data if r.get("verified"))
    print(f"Loaded {len(data)} posts ({verified_count} already verified).")

    for idx, rec in enumerate(data):
        if rec.get("verified"):
            continue
        while True:
            show_record(idx, rec)
            cmd = input("\n[Enter]=Verify & Next | [e]=Edit span | [s]=Skip | [q]=Save & Quit: ").strip().lower()
            if cmd == "":
                rec["verified"] = True
                break
            elif cmd == "e":
                edit_span(rec["tokens"], rec["ner_tags"])
            elif cmd == "s":
                break
            elif cmd == "q":
                with open(JSON_PATH, "w", encoding="utf-8") as f:
                    json.dump(data, f, ensure_ascii=False, indent=2)
                done = sum(1 for r in data if r.get("verified"))
                print(f"Saved progress. Verified posts so far: {done}/{len(data)}")
                return

    with open(JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    done = sum(1 for r in data if r.get("verified"))
    print(f"Finished! Total verified posts: {done}/{len(data)}")

if __name__ == "__main__":
    run_review()