import argparse
import json
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

DEFAULT_MODEL_DIR = Path("models/afroxlmr-job-ner/best_model")
DEFAULT_OUT_PATH = Path("models/afroxlmr-job-ner/sample_predictions.json")

SAMPLE_POSTS = [
    (
        "Senior Software Engineer needed in Addis Ababa. Apply now with Commercial Bank of Ethiopia "
        "or contact HR for full details."
    ),
    (
        "የስራው መጠሪያ : Junior Accountant አድራሻ : ቦሌ አዲስ አበባ የስራው አይነት : ቋሚ"
    ),
    (
        "Urgent hiring: Sales & Marketing Officer at Habesha Breweries in Hawassa. "
        "የስራው ዝርዝር : ሽያጭ እና ማርኬቲንግ ባለሙያ"
    ),
]


def decode_spans_from_offsets(text: str, offsets, pred_ids, id2label: dict):
    """Merge contiguous B-/I- predictions and snap character spans to clean word boundaries."""
    spans = []
    cur_type = None
    cur_start = None
    cur_end = None

    def flush():
        nonlocal cur_type, cur_start, cur_end
        if cur_type is not None and cur_start is not None and cur_end is not None:
            s_idx, e_idx = cur_start, cur_end
            while s_idx > 0 and not text[s_idx - 1].isspace():
                s_idx -= 1
            while e_idx < len(text) and not text[e_idx].isspace():
                e_idx += 1
            span_text = text[s_idx:e_idx].strip(" :.,;!?()[]{}\"'`")
            if span_text:
                spans.append(
                    {
                        "entity": cur_type,
                        "text": span_text,
                        "start": s_idx,
                        "end": e_idx,
                    }
                )
        cur_type = None
        cur_start = None
        cur_end = None

    for (start_ch, end_ch), p_id in zip(offsets, pred_ids):
        if start_ch == end_ch:
            continue
        tag = id2label.get(int(p_id), "O")

        if tag == "O":
            flush()
        elif tag.startswith("B-"):
            flush()
            cur_type = tag[2:]
            cur_start = start_ch
            cur_end = end_ch
        elif tag.startswith("I-"):
            ent_type = tag[2:]
            if cur_type == ent_type and cur_start is not None:
                cur_end = end_ch
            else:
                # Start a new span if tag type differs or no active B- precedes it
                flush()
                cur_type = ent_type
                cur_start = start_ch
                cur_end = end_ch
        else:
            flush()

    flush()
    return spans


def predict_text(text: str, tokenizer, model, device, max_length: int = 192):
    model.eval()
    encoded = tokenizer(
        text,
        truncation=True,
        max_length=max_length,
        return_offsets_mapping=True,
        return_tensors="pt",
    )
    offsets = encoded.pop("offset_mapping")[0].tolist()
    inputs = {k: v.to(device) for k, v in encoded.items()}

    with torch.no_grad():
        logits = model(**inputs).logits[0].cpu().numpy()

    pred_ids = np.argmax(logits, axis=-1)
    id2label = model.config.id2label
    return decode_spans_from_offsets(text, offsets, pred_ids, id2label)


def main():
    parser = argparse.ArgumentParser(description="Run NER inference on raw job postings.")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--text", type=str, default=None, help="Single job posting text to predict on.")
    parser.add_argument(
        "--input-file",
        type=Path,
        default=None,
        help="JSON list of strings or .txt with one post per line.",
    )
    parser.add_argument("--out-path", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument("--max-length", type=int, default=192)
    args = parser.parse_args()

    if not args.model_dir.exists():
        raise FileNotFoundError(f"Model directory not found: {args.model_dir}")

    if args.text is not None:
        texts = [args.text]
    elif args.input_file is not None:
        if not args.input_file.exists():
            raise FileNotFoundError(f"Input file not found: {args.input_file}")
        raw = args.input_file.read_text(encoding="utf-8")
        if args.input_file.suffix.lower() == ".json":
            data = json.loads(raw)
            texts = [
                item["text"] if isinstance(item, dict) and "text" in item else str(item)
                for item in data
            ]
        else:
            texts = [line.strip() for line in raw.splitlines() if line.strip()]
    else:
        texts = SAMPLE_POSTS

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir))
    model = AutoModelForTokenClassification.from_pretrained(str(args.model_dir)).to(device)

    results = []
    for idx, post_text in enumerate(texts):
        entities = predict_text(post_text, tokenizer, model, device, max_length=args.max_length)
        results.append({"id": idx, "text": post_text, "entities": entities})

        print(f"\n--- Post #{idx} ---")
        print(f"Text: {post_text}")
        if not entities:
            print("Entities: [none]")
        else:
            for ent in entities:
                print(f"  - [{ent['entity']}] \"{ent['text']}\" ({ent['start']}:{ent['end']})")

    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    args.out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved predictions to: {args.out_path.resolve()}")


if __name__ == "__main__":
    main()