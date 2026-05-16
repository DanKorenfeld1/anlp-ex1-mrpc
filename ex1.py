"""ex1.py - Fine-tune bert-base-uncased on the MRPC paraphrase task.

Supports training (--do_train), prediction (--do_predict), or both in the
same invocation. Training writes one summary line to res.txt and saves the
final model under ./out/<run-name>/. Prediction writes predictions.txt in
the format `sentence1###sentence2###label` (one row per test example).
"""

# `argparse` parses the command-line flags listed below.
import argparse
# `os` lets us build cross-platform paths and set W&B environment variables.
import os

# `numpy` is used to convert the model's raw logits into integer class predictions via argmax.
import numpy as np
# `torch` is needed so we can detect whether a CUDA GPU is available (controls fp16).
import torch
# `load_dataset` downloads the MRPC split of GLUE from the Hugging Face Hub.
from datasets import load_dataset
# `evaluate` provides the standard accuracy metric used by the Trainer's `compute_metrics`.
import evaluate
# All Hugging Face Transformers building blocks we need in one import.
from transformers import (
    AutoTokenizer,                       # Loads BERT's WordPiece tokenizer.
    AutoModelForSequenceClassification,  # Adds a 2-class classifier head on top of BERT.
    Trainer,                             # The training/evaluation/prediction loop.
    TrainingArguments,                   # Hyper-parameters and behaviour switches for the Trainer.
    DataCollatorWithPadding,             # Implements dynamic per-batch padding (one batch at a time).
    set_seed,                            # Seeds Python, NumPy, and PyTorch for reproducibility.
)


# ---------------------------------------------------------------------------
# Command-line interface.
# The nine arguments accepted by this script.
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    # A short description shows up if the user runs `python ex1.py --help`.
    parser = argparse.ArgumentParser(description="Fine-tune BERT on GLUE/MRPC.")

    # How many training examples to use. -1 means "use the full split".
    parser.add_argument("--max_train_samples", type=int, default=-1)
    # How many validation examples to use during in-training evaluation. -1 means all.
    parser.add_argument("--max_eval_samples", type=int, default=-1)
    # How many test examples to predict on. -1 means all.
    parser.add_argument("--max_predict_samples", type=int, default=-1)

    # Number of full passes over the training set.
    parser.add_argument("--num_train_epochs", type=int, default=3)
    # Learning rate used by AdamW (the Trainer's default optimizer).
    parser.add_argument("--lr", type=float, default=2e-5)
    # Train batch size. Eval uses the same value below for simplicity.
    parser.add_argument("--batch_size", type=int, default=16)

    # Boolean switch: if present, run the training phase.
    parser.add_argument("--do_train", action="store_true")
    # Boolean switch: if present, run the prediction phase and write predictions.txt.
    parser.add_argument("--do_predict", action="store_true")
    # Path to a saved model directory. Required for predict-only runs; ignored when training.
    parser.add_argument("--model_path", type=str, default=None)

    return parser


# ---------------------------------------------------------------------------
# Tokenization helper. MRPC is a sentence-pair task, so we feed both sentences
# to the tokenizer and let it produce the `[CLS] s1 [SEP] s2 [SEP]` sequence
# along with `token_type_ids` distinguishing the two segments.
# ---------------------------------------------------------------------------
def make_tokenize_fn(tokenizer):
    # Returning a closure lets us pass the function to `Dataset.map` cleanly.
    def tokenize(batch):
        # `truncation=True` cuts any pair longer than the model max length (512 for BERT).
        # We deliberately do NOT pass `padding=...` here - padding is done dynamically
        # at batch time by the DataCollatorWithPadding.
        return tokenizer(batch["sentence1"], batch["sentence2"], truncation=True)
    return tokenize


# ---------------------------------------------------------------------------
# Metric computation. Loaded once at import time and reused for every eval call.
# ---------------------------------------------------------------------------
# The `accuracy` metric returns a dict like {"accuracy": 0.84}. It comes from the
# Hugging Face `evaluate` library and matches the format the Trainer expects.
accuracy_metric = evaluate.load("accuracy")


def compute_metrics(eval_pred):
    # `eval_pred` is a tuple (predictions, labels). predictions are raw logits of shape [N, 2].
    logits, labels = eval_pred
    # argmax over the class dimension turns logits into integer class indices [N].
    preds = np.argmax(logits, axis=-1)
    # The metric library handles the actual accuracy calculation (matches divided by total).
    return accuracy_metric.compute(predictions=preds, references=labels)


# ---------------------------------------------------------------------------
# Deterministic save path for the trained model. Built from the hyper-parameters
# so the user can always run `--do_predict --model_path out/lr2e-05_bs16_ep3`
# without needing extra CLI flags beyond the 9 specified by the exercise.
# ---------------------------------------------------------------------------
def build_model_dir(args) -> str:
    # Example output: out/lr2e-05_bs16_ep3
    return os.path.join("out", f"lr{args.lr}_bs{args.batch_size}_ep{args.num_train_epochs}")


# ---------------------------------------------------------------------------
# Append one summary line to res.txt in the format shown by the example file
# from Moodle: "epoch_num: X, lr: Y, batch_size: Z, eval_acc: W".
# ---------------------------------------------------------------------------
def append_res_line(num_epochs: int, lr: float, batch_size: int, eval_acc: float) -> None:
    # Mode "a" creates res.txt if it doesn't exist and appends to it otherwise.
    with open("res.txt", "a", encoding="utf-8") as f:
        # `:.4f` matches the 4-decimal precision of the Moodle example (e.g. 0.7598).
        f.write(
            f"epoch_num: {num_epochs}, lr: {lr}, batch_size: {batch_size}, "
            f"eval_acc: {eval_acc:.4f}\n"
        )


# ---------------------------------------------------------------------------
# Main entry point.
# ---------------------------------------------------------------------------
def main() -> None:
    # Parse CLI flags into an argparse.Namespace.
    args = build_arg_parser().parse_args()

    # Tell W&B which project to log to. `setdefault` respects an externally-set value,
    # allowing the project to be overridden or W&B disabled via environment variables.
    os.environ.setdefault("WANDB_PROJECT", "anlp-ex1-mrpc")

    # Set the seed for Python, NumPy, and PyTorch so results are reproducible.
    set_seed(42)

    # Download the MRPC split of GLUE. Returns a DatasetDict with "train", "validation", "test".
    raw_datasets = load_dataset("nyu-mll/glue", "mrpc")

    # Apply the --max_*_samples flags. `select(range(n))` keeps the first n rows.
    if args.max_train_samples != -1:
        raw_datasets["train"] = raw_datasets["train"].select(range(args.max_train_samples))
    if args.max_eval_samples != -1:
        raw_datasets["validation"] = raw_datasets["validation"].select(range(args.max_eval_samples))
    if args.max_predict_samples != -1:
        raw_datasets["test"] = raw_datasets["test"].select(range(args.max_predict_samples))

    # Load the WordPiece tokenizer that matches the bert-base-uncased checkpoint.
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

    # Tokenize all three splits in batched mode for speed. We keep the original `sentence1`
    # and `sentence2` columns because we need them later when writing predictions.txt.
    tokenized_datasets = raw_datasets.map(make_tokenize_fn(tokenizer), batched=True)

    # Dynamic padding: this collator pads each batch only to the longest sequence in that
    # batch, which is faster and more memory-efficient than padding everything to 512.
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # Load the model. Two cases: a fresh BERT for training, or a saved fine-tune for predict-only.
    if args.do_train:
        # Start from the public bert-base-uncased weights. `num_labels=2` adds a randomly-
        # initialized 2-class classifier head on top of the [CLS] representation.
        model = AutoModelForSequenceClassification.from_pretrained(
            "bert-base-uncased", num_labels=2
        )
    elif args.do_predict:
        # Predict-only mode requires --model_path to point to a previously saved model.
        if args.model_path is None:
            raise ValueError("--do_predict without --do_train requires --model_path.")
        # Load the fine-tuned model and its weights from disk.
        model = AutoModelForSequenceClassification.from_pretrained(args.model_path)
    else:
        # If neither flag is given there is nothing for the script to do.
        raise ValueError("You must pass --do_train and/or --do_predict.")

    # Path where the final model (and tokenizer) will be saved after training.
    model_dir = build_model_dir(args)

    # All hyper-parameters and behaviour switches for the Trainer go here.
    training_args = TrainingArguments(
        output_dir=model_dir,                           # Trainer's working directory for logs.
        num_train_epochs=args.num_train_epochs,         # User-controlled number of epochs.
        learning_rate=args.lr,                          # User-controlled learning rate.
        per_device_train_batch_size=args.batch_size,    # Train batch size on each device.
        per_device_eval_batch_size=args.batch_size,     # Eval batch size mirrors train batch size.
        weight_decay=0.01,                              # Standard weight decay for BERT fine-tuning.
        warmup_ratio=0.1,                               # Linear LR warmup over the first 10% of steps.
        logging_steps=1,                                # Log training metrics every step.
        eval_strategy="epoch",                          # Run validation once at the end of each epoch.
        save_strategy="no",                             # We only need the final model; skip intermediate checkpoints.
        report_to="wandb",                              # Stream training and eval metrics to Weights & Biases.
        run_name=f"lr{args.lr}_bs{args.batch_size}_ep{args.num_train_epochs}",  # Human-readable W&B run name.
        seed=42,                                        # Seed used by the Trainer for shuffling, etc.
        fp16=torch.cuda.is_available(),                 # Half-precision training when a CUDA GPU exists.
    )

    # Wire everything together into a single Trainer object.
    trainer = Trainer(
        model=model,                                          # Model to train / predict with.
        args=training_args,                                   # The TrainingArguments built above.
        train_dataset=tokenized_datasets["train"] if args.do_train else None,  # Skip if not training.
        eval_dataset=tokenized_datasets["validation"],        # Used during training and by trainer.evaluate().
        tokenizer=tokenizer,                                  # Lets the Trainer save the tokenizer with the model.
        data_collator=data_collator,                          # Performs dynamic padding per batch.
        compute_metrics=compute_metrics,                      # Function called to score eval predictions.
    )

    # ---- TRAIN ----
    if args.do_train:
        # Run the full fine-tuning loop. Logs every step to W&B; runs eval at each epoch end.
        trainer.train()
        # Compute the final validation accuracy that we will record in res.txt.
        eval_metrics = trainer.evaluate()
        # Persist the final model weights and the tokenizer so --do_predict can reload them later.
        trainer.save_model(model_dir)
        tokenizer.save_pretrained(model_dir)
        # Append one row to res.txt summarizing this configuration's validation accuracy.
        append_res_line(
            num_epochs=args.num_train_epochs,
            lr=args.lr,
            batch_size=args.batch_size,
            eval_acc=eval_metrics["eval_accuracy"],
        )

    # ---- PREDICT ----
    if args.do_predict:
        # Switch the model to inference mode (disables dropout and batch-norm updates).
        model.eval()
        # Run a forward pass over the (possibly sliced) test set.
        prediction_output = trainer.predict(tokenized_datasets["test"])
        # Convert raw logits [N, 2] into integer class predictions [N] by taking argmax.
        preds = np.argmax(prediction_output.predictions, axis=-1)

        # Use the RAW (untokenized) sentences so predictions.txt contains readable text,
        # not WordPiece IDs. The split was already sliced above, so `i` indexes the same rows.
        test_split = raw_datasets["test"]
        # Mode "w" overwrites any previous predictions.txt - we always want a fresh file.
        with open("predictions.txt", "w", encoding="utf-8") as f:
            for i, pred in enumerate(preds):
                # Format mandated by the Moodle example file: "<s1>###<s2>###<label>".
                s1 = test_split[i]["sentence1"]
                s2 = test_split[i]["sentence2"]
                f.write(f"{s1}###{s2}###{int(pred)}\n")


# Standard Python entry-point guard so `import ex1` doesn't run training accidentally.
if __name__ == "__main__":
    main()
