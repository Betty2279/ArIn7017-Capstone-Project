import inspect
import json
from pathlib import Path
import numpy as np
import torch
from seqeval.metrics import classification_report, f1_score
from seqeval.scheme import IOB2
from torch.utils.data import Dataset
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
)

MODEL_NAME = "Davlan/afro-xlmr-base"
OUTPUT_DIR = Path("models/afroxlmr-job-ner")

LABEL_LIST = [
    "O",
    "B-COMPANY",
    "I-COMPANY",
    "B-JOB_TITLE",
    "I-JOB_TITLE",
    "B-LOCATION",
    "I-LOCATION",
]
LABEL2ID = {label: idx for idx, label in enumerate(LABEL_LIST)}
ID2LABEL = {idx: label for idx, label in enumerate(LABEL_LIST)}


def resolve_data_dir() -> Path:
    candidates = [
        Path("data/splits"),
        Path("data/processed"),
        Path("data"),
        Path("."),
    ]
    for folder in candidates:
        if (folder / "train.json").exists() and (folder / "val.json").exists():
            return folder
    # Fallback recursive search if splits live in another subfolder
    for match in Path(".").rglob("train.json"):
        parent = match.parent
        if (parent / "val.json").exists():
            return parent
    raise FileNotFoundError(
        "Could not find train.json and val.json. Run scripts/05_audit_and_split.py first."
    )


def load_records(file_path: Path):
    return json.loads(file_path.read_text(encoding="utf-8"))


class JobNERDataset(Dataset):
    def __init__(self, records, tokenizer, max_length=192):
        self.encodings = []
        for rec in records:
            tokens = rec["tokens"]
            tags = rec["ner_tags"]
            tokenized = tokenizer(
                tokens,
                is_split_into_words=True,
                truncation=True,
                max_length=max_length,
            )
            word_ids = tokenized.word_ids()
            aligned_labels = []
            prev_word_idx = None
            for word_idx in word_ids:
                if word_idx is None:
                    aligned_labels.append(-100)
                elif word_idx != prev_word_idx:
                    aligned_labels.append(LABEL2ID[tags[word_idx]])
                else:
                    # Mask subword continuation pieces so each word is evaluated once
                    aligned_labels.append(-100)
                prev_word_idx = word_idx

            tokenized["labels"] = aligned_labels
            self.encodings.append(tokenized)

    def __len__(self):
        return len(self.encodings)

    def __getitem__(self, idx):
        return self.encodings[idx]


def decode_predictions(predictions, labels):
    pred_ids = np.argmax(predictions, axis=-1)
    true_seqs = []
    pred_seqs = []
    for pred_row, label_row in zip(pred_ids, labels):
        t_seq = []
        p_seq = []
        for p_id, l_id in zip(pred_row, label_row):
            if l_id != -100:
                t_seq.append(ID2LABEL[int(l_id)])
                p_seq.append(ID2LABEL[int(p_id)])
        true_seqs.append(t_seq)
        pred_seqs.append(p_seq)
    return true_seqs, pred_seqs


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    true_seqs, pred_seqs = decode_predictions(logits, labels)
    return {
        "strict_f1": float(
            f1_score(true_seqs, pred_seqs, mode="strict", scheme=IOB2, zero_division=0)
        )
    }


def evaluate_and_print(trainer, dataset, split_name: str):
    out = trainer.predict(dataset)
    true_seqs, pred_seqs = decode_predictions(out.predictions, out.label_ids)
    report_str = classification_report(
        true_seqs, pred_seqs, mode="strict", scheme=IOB2, digits=4, zero_division=0
    )
    print(f"\n=== {split_name} Classification Report (Strict Span-Level) ===")
    print(report_str)
    return report_str


def build_training_args(use_cuda: bool) -> TrainingArguments:
    kwargs = {
        "output_dir": str(OUTPUT_DIR),
        "save_strategy": "epoch",
        "learning_rate": 3e-5,
        "per_device_train_batch_size": 8 if use_cuda else 16,
        "per_device_eval_batch_size": 16,
        "num_train_epochs": 4 if not use_cuda else 6,
        "weight_decay": 0.01,
        "load_best_model_at_end": True,
        "metric_for_best_model": "strict_f1",
        "greater_is_better": True,
        "save_total_limit": 2,
        "logging_steps": 15,
        "report_to": "none",
        "seed": 42,
    }
    sig = inspect.signature(TrainingArguments.__init__).parameters
    if "eval_strategy" in sig:
        kwargs["eval_strategy"] = "epoch"
    else:
        kwargs["evaluation_strategy"] = "epoch"

    return TrainingArguments(**kwargs)


def main():
    use_cuda = torch.cuda.is_available()
    device_name = "cuda" if use_cuda else "cpu"
    print(f"Using device: {device_name}")

    data_dir = resolve_data_dir()
    print(f"Loading dataset splits from: {data_dir.resolve()}")

    train_records = load_records(data_dir / "train.json")
    val_records = load_records(data_dir / "val.json")
    test_path = data_dir / "test.json"
    test_records = load_records(test_path) if test_path.exists() else []

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    max_len = 192 if not use_cuda else 256

    train_ds = JobNERDataset(train_records, tokenizer, max_length=max_len)
    val_ds = JobNERDataset(val_records, tokenizer, max_length=max_len)
    test_ds = JobNERDataset(test_records, tokenizer, max_length=max_len) if test_records else None

    model = AutoModelForTokenClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABEL_LIST),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)
    training_args = build_training_args(use_cuda=use_cuda)

    trainer_kwargs = {
        "model": model,
        "args": training_args,
        "train_dataset": train_ds,
        "eval_dataset": val_ds,
        "data_collator": data_collator,
        "compute_metrics": compute_metrics,
    }
    trainer_sig = inspect.signature(Trainer.__init__).parameters
    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_sig:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = Trainer(**trainer_kwargs)

    checkpoints = sorted(
        OUTPUT_DIR.glob("checkpoint-*"),
        key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
    )
    resume_ckpt = str(checkpoints[-1]) if checkpoints else None
    if resume_ckpt:
        print(f"Resuming from checkpoint: {resume_ckpt}")
    trainer.train(resume_from_checkpoint=resume_ckpt)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    best_model_dir = OUTPUT_DIR / "best_model"
    trainer.save_model(str(best_model_dir))
    tokenizer.save_pretrained(str(best_model_dir))
    print(f"\nSaved best checkpoint to: {best_model_dir.resolve()}")

    val_report = evaluate_and_print(trainer, val_ds, "Validation Set")
    test_report = ""
    if test_ds is not None:
        test_report = evaluate_and_print(trainer, test_ds, "Test Set")

    summary_path = OUTPUT_DIR / "evaluation_summary.txt"
    summary_path.write_text(
        f"Model: {MODEL_NAME}\nData Dir: {data_dir.resolve()}\n\n"
        f"=== Validation Set ===\n{val_report}\n"
        + (f"\n=== Test Set ===\n{test_report}\n" if test_report else ""),
        encoding="utf-8",
    )
    print(f"Saved evaluation report to: {summary_path.resolve()}")


if __name__ == "__main__":
    main()