
import json
from pathlib import Path
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from seqeval.metrics import classification_report, f1_score
import warnings
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=ConvergenceWarning)
DATA_DIR = Path("data/processed")
ORG_CUES = {
    "plc", "s.c", "s.c.", "ltd", "inc", "corp", "company", "group", "bank",
    "hotel", "hotels", "resorts", "school", "college", "university", "hospital",
    "clinic", "agency", "enterprise", "enterprises", "foundation", "ngo",
    "ethiopia", "ባንክ", "ድርጅት", "ኮሌጅ", "ሆስፒታል", "ትምህርት", "ቤት", "ማህበር", "ኃ/የተ/የግ/ማህበር"
}
ROLE_CUES = {
    "manager", "officer", "engineer", "designer", "developer", "teacher",
    "pharmacist", "druggist", "accountant", "assistant", "specialist",
    "expert", "marketer", "animator", "secretary", "director", "coordinator",
    "supervisor", "technician", "driver", "guard", "nurse", "doctor",
    "ባለሙያ", "ኃላፊ", "መምህር", "ረዳት", "ሰራተኛ", "አስተባባሪ", "ነጂ", "ጥበቃ"
}
DELIMS = {"/", "&", ",", "-", "–", "—", "|", "and", "እና", "ወይም"}


def clean_tok(t: str) -> str:
    return t.strip("-•:;,/()[]{}\"'").lower()


def token_features(tokens: list[str], i: int) -> dict:
    tok = tokens[i]
    low = tok.lower()
    cln = clean_tok(tok)
    prev_tok = tokens[i - 1] if i > 0 else "<BOS>"
    next_tok = tokens[i + 1] if i + 1 < len(tokens) else "<EOS>"
    prev2_tok = tokens[i - 2] if i > 1 else "<BOS2>"
    next2_tok = tokens[i + 2] if i + 2 < len(tokens) else "<EOS2>"

    return {
        "tok": low,
        "clean_tok": cln,
        "prefix2": cln[:2],
        "prefix3": cln[:3],
        "prefix4": cln[:4],
        "suffix2": cln[-2:],
        "suffix3": cln[-3:],
        "suffix4": cln[-4:],
        "is_digit": tok.isdigit(),
        "has_digit": any(ch.isdigit() for ch in tok),
        "is_punct": not any(ch.isalnum() for ch in tok),
        "is_delim": low in DELIMS,
        "starts_dash": tok.startswith("-"),
        "is_title_case": tok[:1].isupper() or (len(tok) > 1 and tok[0] in "-(" and tok[1].isupper()),
        "is_all_upper": tok.isupper() and len(tok) > 1,
        "is_org_cue": cln in ORG_CUES,
        "is_role_cue": cln in ROLE_CUES,
        "prev_is_org_cue": clean_tok(prev_tok) in ORG_CUES,
        "next_is_org_cue": clean_tok(next_tok) in ORG_CUES,
        "prev_is_role_cue": clean_tok(prev_tok) in ROLE_CUES,
        "next_is_role_cue": clean_tok(next_tok) in ROLE_CUES,
        "prev_is_delim": prev_tok.lower() in DELIMS,
        "next_is_delim": next_tok.lower() in DELIMS,
        "prev_tok": prev_tok.lower(),
        "next_tok": next_tok.lower(),
        "prev2_tok": prev2_tok.lower(),
        "next2_tok": next2_tok.lower(),
        "bigram_prev": f"{prev_tok.lower()}_{low}",
        "bigram_next": f"{low}_{next_tok.lower()}",
        "trigram_ctx": f"{prev_tok.lower()}_{low}_{next_tok.lower()}",
        "in_first_10": i < 10,
        "in_first_25": i < 25,
        "pos_bucket": min(i // 10, 10),
    }


def build_xy(records: list[dict], vec: DictVectorizer | None = None, fit: bool = False):
    feats, targets = [], []
    for rec in records:
        tokens, tags = rec["tokens"], rec["ner_tags"]
        for i, tag in enumerate(tags):
            feats.append(token_features(tokens, i))
            targets.append(tag)
    if fit:
        vec = DictVectorizer(sparse=True)
        X = vec.fit_transform(feats)
    else:
        X = vec.transform(feats)
    return X, targets, vec


def predict_sequences(records: list[dict], clf: LogisticRegression, vec: DictVectorizer) -> list[list[str]]:
    preds = []
    for rec in records:
        tokens = rec["tokens"]
        if not tokens:
            preds.append([])
            continue
        X = vec.transform([token_features(tokens, i) for i in range(len(tokens))])
        seq_pred = list(clf.predict(X))

        cleaned = []
        prev = "O"
        for tag in seq_pred:
            if tag.startswith("I-"):
                ent = tag[2:]
                if prev not in (f"B-{ent}", f"I-{ent}"):
                    tag = f"B-{ent}"
            cleaned.append(tag)
            prev = tag

        for idx in range(len(cleaned) - 1, -1, -1):
            if cleaned[idx] != "O" and tokens[idx].lower() in DELIMS:
                is_end = (idx == len(cleaned) - 1) or (cleaned[idx + 1] == "O") or cleaned[idx + 1].startswith("B-")
                if is_end:
                    cleaned[idx] = "O"
        preds.append(cleaned)
    return preds


def main() -> None:
    train_data = json.loads((DATA_DIR / "train.json").read_text(encoding="utf-8"))
    val_data = json.loads((DATA_DIR / "val.json").read_text(encoding="utf-8"))
    test_data = json.loads((DATA_DIR / "test.json").read_text(encoding="utf-8"))

    X_train, y_train, vec = build_xy(train_data, fit=True)
    y_val_true = [r["ner_tags"] for r in val_data]

    best_c, best_cw, best_f1, best_clf = 2.0, None, -1.0, None
    for cw in [None, "balanced"]:
        for c in [0.5, 1.0, 2.0, 5.0]:
            clf = LogisticRegression(max_iter=1500, C=c, class_weight=cw)
            clf.fit(X_train, y_train)
            val_f1 = f1_score(y_val_true, predict_sequences(val_data, clf, vec))
            print(f"C={c:<4} class_weight={str(cw):<8} -> Val Strict Micro F1: {val_f1:.4f}")
            if val_f1 > best_f1:
                best_f1, best_c, best_cw, best_clf = val_f1, c, cw, clf

    print(f"\nBest Val Config: C={best_c}, class_weight={best_cw} (Val Micro F1={best_f1:.4f})\n")
    print("=== Validation Report (Best Config) ===")
    print(classification_report(y_val_true, predict_sequences(val_data, best_clf, vec), digits=4))

    y_test_true = [r["ner_tags"] for r in test_data]
    y_test_pred = predict_sequences(test_data, best_clf, vec)
    print("=== Test Set Classification Report (Strict Span-Level) ===")
    print(classification_report(y_test_true, y_test_pred, digits=4))


if __name__ == "__main__":
    main()
