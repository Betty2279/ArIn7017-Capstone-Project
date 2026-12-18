import re
import pandas as pd
from pathlib import Path

# Matches Ethiopian mobile/landline formats (+251..., 09..., 07..., or spaced/hyphenated digits)
PHONE_PATTERN = re.compile(r"(?:\+251|0)(?:9|7)\d(?:[\s.-]?\d){7}")
# Matches Telegram usernames/handles (e.g., @username)
HANDLE_PATTERN = re.compile(r"(?<!\w)@[A-Za-z0-9_]{3,}")
# Matches email addresses
EMAIL_PATTERN = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")

def anonymize_text(text: str) -> tuple[str, dict]:
    phones = PHONE_PATTERN.findall(text)
    emails = EMAIL_PATTERN.findall(text)

    cleaned = EMAIL_PATTERN.sub("[EMAIL_REDACTED]", text)
    cleaned = PHONE_PATTERN.sub("[PHONE_REDACTED]", cleaned)

    # Mask @handles while avoiding double-masking our own placeholders
    handles = [
        h for h in HANDLE_PATTERN.findall(cleaned)
        if not h.endswith("_REDACTED]")
    ]
    cleaned = re.sub(
        r"(?<!\w)@(?!PHONE_REDACTED\]|TG_HANDLE_REDACTED\]|EMAIL_REDACTED\])[A-Za-z0-9_]{3,}",
        "[TG_HANDLE_REDACTED]",
        cleaned,
    )

    # Collapse extra blank lines while keeping single newlines
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()

    counts = {
        "phones_masked": len(phones),
        "handles_masked": len(handles),
        "emails_masked": len(emails),
    }
    return cleaned, counts

if __name__ == "__main__":
    input_csv = Path("data/raw/amharic_jobs_raw.csv")
    output_csv = Path("data/processed/amharic_jobs_anonymized.csv")
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    if not input_csv.exists():
        raise FileNotFoundError(f"Missing {input_csv}. Run 01_collect_telegram.py first.")

    df = pd.read_csv(input_csv)
    cleaned_texts = []
    total_phones = total_handles = total_emails = 0

    for raw in df["raw_text"].fillna(""):
        cleaned, counts = anonymize_text(str(raw))
        cleaned_texts.append(cleaned)
        total_phones += counts["phones_masked"]
        total_handles += counts["handles_masked"]
        total_emails += counts["emails_masked"]

    df["clean_text"] = cleaned_texts
    df.to_csv(output_csv, index=False, encoding="utf-8-sig")

    print(f"Saved {len(df)} anonymized posts -> {output_csv}")
    print(f"Masked phones:   {total_phones}")
    print(f"Masked handles:  {total_handles}")
    print(f"Masked emails:   {total_emails}")
    print(f"Total PII items: {total_phones + total_handles + total_emails}")