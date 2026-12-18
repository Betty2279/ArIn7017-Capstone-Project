import json
from pathlib import Path
from importlib.util import spec_from_file_location, module_from_spec

# Load functions directly from scripts/06_train_baseline.py
spec = spec_from_file_location("baseline", Path("scripts/06_train_baseline.py"))
baseline = module_from_spec(spec)
spec.loader.exec_module(baseline)

from sklearn.linear_model import LogisticRegression
from seqeval.metrics import classification_report


def extract_spans(tokens: list[str], tags: list[str]) -> list[tuple[str, int, int, str]]:
    spans = []
    start, ent = None, None
    for i, tag in enumerate(tags + ["O"]):
        if tag.startswith("B-"):
            if ent is not None:
                spans.append((ent, start, i, " ".join(tokens[start:i])))
            ent, start = tag[2:], i
        elif tag.startswith("I-"):
            cur = tag[2:]
            if ent != cur or start is None:
                if ent is not None:
                    spans.append((ent, start, i, " ".join(tokens[start:i])))
                ent, start = cur, i
        else:
            if ent is not None:
                spans.append((ent, start, i, " ".join(tokens[start:i])))
            ent, start = None, None
    return spans


def main() -> None:
    data_dir = Path("data/processed")
    train_data = json.loads((data_dir / "train.json").read_text(encoding="utf-8"))
    val_data = json.loads((data_dir / "val.json").read_text(encoding="utf-8"))

    X_train, y_train, vec = baseline.build_xy(train_data, fit=True)
    clf = LogisticRegression(max_iter=1000, C=2.0)
    clf.fit(X_train, y_train)

    y_val_true = [r["ner_tags"] for r in val_data]
    y_val_pred = baseline.predict_sequences(val_data, clf, vec)

    print("=== Validation Classification Report ===")
    print(classification_report(y_val_true, y_val_pred, digits=4))

    print("=== Sample Validation Errors (FP & FN) ===")
    shown = 0
    for rec, t_tags, p_tags in zip(val_data, y_val_true, y_val_pred):
        t_spans = set(extract_spans(rec["tokens"], t_tags))
        p_spans = set(extract_spans(rec["tokens"], p_tags))
        fn = sorted(t_spans - p_spans)
        fp = sorted(p_spans - t_spans)
        if fn or fp:
            print(f"\nID {rec.get('id')}:")
            for item in fn:
                print(f"  [MISSED / FN] {item[0]}: '{item[3]}' (tokens {item[1]}:{item[2]})")
            for item in fp:
                print(f"  [WRONG  / FP] {item[0]}: '{item[3]}' (tokens {item[1]}:{item[2]})")
            shown += 1
            if shown >= 15:
                break


if __name__ == "__main__":
    main()