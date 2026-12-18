import json
import re
import pandas as pd
from pathlib import Path

def contains_amharic(text: str, min_chars: int = 15) -> bool:
    ethiopic_chars = re.findall(r"[\u1200-\u137F]", text)
    return len(ethiopic_chars) >= min_chars

def clean_json_text(text_field) -> str:
    if isinstance(text_field, str):
        return text_field.strip()
    if isinstance(text_field, list):
        return "".join(
            item if isinstance(item, str) else item.get("text", "")
            for item in text_field
        ).strip()
    return ""

def parse_local_json(json_path: str, max_samples: int = 650) -> pd.DataFrame:
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    channel_name = data.get("name", "Telegram_Export")
    records, seen = [], set()

    for msg in data.get("messages", []):
        if msg.get("type") != "message":
            continue
        raw_text = clean_json_text(msg.get("text", ""))
        if not raw_text or not contains_amharic(raw_text):
            continue

        norm_key = re.sub(r"\s+", " ", raw_text)[:120]
        if norm_key in seen:
            continue
        seen.add(norm_key)

        records.append({
            "msg_id": msg.get("id"),
            "channel": channel_name,
            "date": msg.get("date", "")[:10],
            "raw_text": raw_text
        })
        if len(records) >= max_samples:
            break

    return pd.DataFrame(records)

if __name__ == "__main__":
    local_json = Path("data/raw/result.json")
    output_csv = Path("data/raw/amharic_jobs_raw.csv")
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    if not local_json.exists():
        raise FileNotFoundError(f"Could not find {local_json}. Place result.json in data/raw/ first.")

    df = parse_local_json(str(local_json), max_samples=650)
    df.to_csv(output_csv, index=False, encoding="utf-8-sig")

    print(f"Saved {len(df)} unique Amharic posts -> {output_csv}")
    if not df.empty:
        print(f"Channel: {df['channel'].iloc[0]}")
        print(f"Date range: {df['date'].min()} to {df['date'].max()}")