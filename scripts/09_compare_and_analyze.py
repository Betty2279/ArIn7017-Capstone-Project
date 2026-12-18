import argparse
import json
from pathlib import Path
import numpy as np
import torch
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score
from seqeval.scheme import IOB2
from transformers import AutoModelForTokenClassification, AutoTokenizer

DEFAULT_MODEL_DIR = Path("models/afroxlmr-job-ner/best_model")
DEFAULT_TEST_PATH = Path("data/processed/test.json")
DEFAULT_OUT_PATH = Path("models/afroxlmr-job-ner/phase4_comparison_and_errors.txt")

LABEL_LIST = [
    "O",
    "B-COMPANY",
    "I-COMPANY",
    "B-JOB_TITLE",
    "I-JOB_TITLE",
    "B-LOCATION",
    "I-LOCATION",
]
ID2LABEL = {idx: label for idx, label in enumerate(LABEL_LIST)}


def extract_spans(tokens, tags):
    """Extract (entity_type, start_idx, end_idx_exclusive, text) using strict IOB2."""
    spans = []
    cur_type = None
    cur_start = None

    def flush(end_idx):
        nonlocal cur_type, cur_start
        if cur_type is not None and cur_start is not None:
            spans.append(
                (cur_type, cur_start, end_idx, " ".join(tokens[cur_start:end_idx]))
            )
        cur_type = None
        cur_start = None

    for i, tag in enumerate(tags):
        if tag == "O":
            flush(i)
        elif tag.startswith("B-"):
            flush(i)
            cur_type = tag[2:]
            cur_start = i
        elif tag.startswith("I-"):
            ent_type = tag[2:]
            if cur_type != ent_type:
                # Broken/dangling I- tag: close any prior span and treat as an invalid/orphan span
                flush(i)
                cur_type = ent_type
                cur_start = i
        else:
            flush(i)

    flush(len(tags))
    return spans


def predict_records(records, tokenizer, model, device, max_length=192):
    model.eval()
    true_seqs = []
    pred_seqs = []
    aligned_tokens_list = []

    for rec in records:
        tokens = rec["tokens"]
        gold_tags = rec["ner_tags"]

        encoded = tokenizer(
            tokens,
            is_split_into_words=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        word_ids = encoded.word_ids(batch_index=0)
        inputs = {k: v.to(device) for k, v in encoded.items()}

        with torch.no_grad():
            logits = model(**inputs).logits[0].cpu().numpy()

        pred_ids = np.argmax(logits, axis=-1)

        kept_tokens = []
        kept_gold = []
        kept_pred = []
        prev_word_idx = None

        for idx, word_idx in enumerate(word_ids):
            if word_idx is None:
                continue
            if word_idx != prev_word_idx and word_idx < len(tokens) and word_idx < len(gold_tags):
                kept_tokens.append(tokens[word_idx])
                kept_gold.append(gold_tags[word_idx])
                kept_pred.append(ID2LABEL[int(pred_ids[idx])])
            prev_word_idx = word_idx

        true_seqs.append(kept_gold)
        pred_seqs.append(kept_pred)
        aligned_tokens_list.append(kept_tokens)

    return aligned_tokens_list, true_seqs, pred_seqs


def find_baseline_metrics_file():
    candidates = [
        Path("models/baseline-job-ner/evaluation_summary.txt"),
        Path("models/logistic_regression/metrics.json"),
        Path("models/baseline/metrics.json"),
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def analyze_entity_errors(tokens_list, true_seqs, pred_seqs, target_types, max_examples=12):
    missed_spans = []      # Gold span not matched by identical predicted span
    spurious_spans = []    # Predicted span not matched by identical gold span
    record_details = []

    for rec_idx, (toks, g_tags, p_tags) in enumerate(zip(tokens_list, true_seqs, pred_seqs)):
        g_spans = extract_spans(toks, g_tags)
        p_spans = extract_spans(toks, p_tags)

        g_set = set((t, s, e) for t, s, e, _ in g_spans)
        p_set = set((t, s, e) for t, s, e, _ in p_spans)

        rec_misses = [sp for sp in g_spans if sp[0] in target_types and (sp[0], sp[1], sp[2]) not in p_set]
        rec_spurious = [sp for sp in p_spans if sp[0] in target_types and (sp[0], sp[1], sp[2]) not in g_set]

        for sp in rec_misses:
            missed_spans.append((rec_idx, sp, g_spans, p_spans, toks))
        for sp in rec_spurious:
            spurious_spans.append((rec_idx, sp, g_spans, p_spans, toks))

        if rec_misses or rec_spurious:
            record_details.append((rec_idx, toks, g_spans, p_spans, rec_misses, rec_spurious))

    return missed_spans, spurious_spans, record_details


def main():
    parser = argparse.ArgumentParser(description="Compare AfroXLMR vs baseline and inspect test errors.")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--test-path", type=Path, default=DEFAULT_TEST_PATH)
    parser.add_argument("--out-path", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument("--baseline-company-f1", type=float, default=0.0)
    parser.add_argument("--baseline-micro-f1", type=float, default=None)
    parser.add_argument("--max-examples", type=int, default=15)
    args = parser.parse_args()

    if not args.model_dir.exists():
        raise FileNotFoundError(f"Model directory not found: {args.model_dir}")
    if not args.test_path.exists():
        raise FileNotFoundError(f"Test split not found: {args.test_path}")

    records = json.loads(args.test_path.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir))
    model = AutoModelForTokenClassification.from_pretrained(str(args.model_dir)).to(device)

    tokens_list, true_seqs, pred_seqs = predict_records(records, tokenizer, model, device)

    afro_micro_p = precision_score(true_seqs, pred_seqs, mode="strict", scheme=IOB2, zero_division=0)
    afro_micro_r = recall_score(true_seqs, pred_seqs, mode="strict", scheme=IOB2, zero_division=0)
    afro_micro_f1 = f1_score(true_seqs, pred_seqs, mode="strict", scheme=IOB2, zero_division=0)
    afro_macro_f1 = f1_score(true_seqs, pred_seqs, mode="strict", scheme=IOB2, average="macro", zero_division=0)

    report_str = classification_report(
        true_seqs, pred_seqs, mode="strict", scheme=IOB2, digits=4, zero_division=0
    )

    baseline_file = find_baseline_metrics_file()
    baseline_note = (
        f"Baseline artifact found at: {baseline_file}"
        if baseline_file
        else "No separate baseline metrics file auto-detected; using CLI baseline values."
    )

    lines = []
    lines.append("=== PHASE 4: AFROXLMR VS. LOGISTIC REGRESSION BASELINE (TEST SET) ===")
    lines.append(f"Model Dir: {args.model_dir.resolve()}")
    lines.append(f"Test File: {args.test_path.resolve()} (records: {len(records)})")
    lines.append(baseline_note)
    lines.append("")
    lines.append(
        f"{'Metric / Entity':<18} | {'LogisticRegression':>18} | {'AfroXLMR':>10} | {'Delta (Afro - LR)':>17}"
    )
    lines.append("-" * 73)

    if args.baseline_micro_f1 is not None:
        delta_micro = afro_micro_f1 - args.baseline_micro_f1
        lines.append(
            f"{'Micro F1 (strict)':<18} | {args.baseline_micro_f1:>18.4f} | {afro_micro_f1:>10.4f} | {delta_micro:>+17.4f}"
        )
    else:
        lines.append(
            f"{'Micro F1 (strict)':<18} | {'(pass --baseline-micro-f1)':>18} | {afro_micro_f1:>10.4f} | {'N/A':>17}"
        )

    report_dict = classification_report(
        true_seqs, pred_seqs, mode="strict", scheme=IOB2, output_dict=True, zero_division=0
    )
    comp_f1 = float(report_dict.get("COMPANY", {}).get("f1-score", 0.0))
    delta_comp = comp_f1 - args.baseline_company_f1
    lines.append(
        f"{'COMPANY F1':<18} | {args.baseline_company_f1:>18.4f} | {comp_f1:>10.4f} | {delta_comp:>+17.4f}"
    )
    lines.append(
        f"{'Micro Precision':<18} | {'N/A':>18} | {afro_micro_p:>10.4f} | {'N/A':>17}"
    )
    lines.append(
        f"{'Micro Recall':<18} | {'N/A':>18} | {afro_micro_r:>10.4f} | {'N/A':>17}"
    )
    lines.append(
        f"{'Macro F1':<18} | {'N/A':>18} | {afro_macro_f1:>10.4f} | {'N/A':>17}"
    )

    lines.append("\n=== FULL AFROXLMR TEST CLASSIFICATION REPORT ===")
    lines.append(report_str)

    missed_spans, spurious_spans, record_details = analyze_entity_errors(
        tokens_list, true_seqs, pred_seqs, target_types={"COMPANY", "JOB_TITLE"}
    )

    lines.append("=== COMPANY & JOB_TITLE ERROR SUMMARY ===")
    lines.append(f"Missed gold spans (False Negatives): {len(missed_spans)}")
    lines.append(f"Extra predicted spans (False Positives): {len(spurious_spans)}")
    lines.append(f"Test records with >=1 COMPANY or JOB_TITLE error: {len(record_details)}")

    lines.append("\n--- Sample Missed Gold Spans (False Negatives) ---")
    for rec_idx, sp, g_spans, p_spans, toks in missed_spans[: args.max_examples]:
        ent_type, s, e, span_text = sp
        pred_on_slice = [
            (pt, ps, pe, " ".join(toks[ps:pe]))
            for pt, ps, pe, _ in p_spans
            if not (pe <= s or ps >= e)
        ]
        snippet = " ".join(toks[max(0, s - 5) : min(len(toks), e + 5)])
        lines.append(
            f"[Record #{rec_idx}] Type={ent_type} | Gold=[{s}:{e}] \"{span_text}\" | "
            f"Overlapping Pred={pred_on_slice} | Context: ...{snippet}..."
        )

    lines.append("\n--- Sample Spurious Predicted Spans (False Positives) ---")
    for rec_idx, sp, g_spans, p_spans, toks in spurious_spans[: args.max_examples]:
        ent_type, s, e, span_text = sp
        gold_on_slice = [
            (gt, gs, ge, " ".join(toks[gs:ge]))
            for gt, gs, ge, _ in g_spans
            if not (ge <= s or gs >= e)
        ]
        snippet = " ".join(toks[max(0, s - 5) : min(len(toks), e + 5)])
        lines.append(
            f"[Record #{rec_idx}] Type={ent_type} | Pred=[{s}:{e}] \"{span_text}\" | "
            f"Overlapping Gold={gold_on_slice} | Context: ...{snippet}..."
        )

    output_text = "\n".join(lines) + "\n"
    print(output_text)

    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    args.out_path.write_text(output_text, encoding="utf-8")
    print(f"Saved comparison and error analysis to: {args.out_path.resolve()}")


if __name__ == "__main__":
    main()