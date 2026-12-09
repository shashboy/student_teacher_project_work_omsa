"""
=====================================================================
 SCRIPT 1 of 3 :  BASELINE  (plain fine-tuning of DistilBERT)
=====================================================================

WHAT THIS SCRIPT DOES
  1. Downloads the SST-2 dataset (movie review sentences).
     label 0 = negative, label 1 = positive.
  2. Fine-tunes DistilBERT on the labels only. There is NO teacher here.
  3. Tests the model and looks at WHERE it fails:
       - long sentences
       - sentences with negation  ("not", "never", "n't", ...)
       - contrast sentences       ("but", "however", ...)
       - overconfident wrong predictions
  4. Saves everything in the "results" folder.

HOW TO RUN (step by step)
  Step 1. Install the packages once (in a terminal):
              pip install torch transformers datasets matplotlib numpy
  Step 2. Do a quick test first. Set QUICK_TEST = True below, then run:
              python 1_baseline.py
          It only takes a few minutes and shows that everything works.
  Step 3. Set QUICK_TEST = False and run it again to get the real results.
  Step 4. Open the "results" folder:
              baseline_results.json        -> all the numbers
              baseline_curves.png          -> loss and accuracy curves
              baseline_wrong_examples.csv  -> every test sentence it got wrong

You do not need to change any code below the SETTINGS section.
"""

import os
import csv
import json
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from transformers import get_linear_schedule_with_warmup
import matplotlib
matplotlib.use("Agg")          # save plots to files, do not open windows
import matplotlib.pyplot as plt


# =====================================================================
# SETTINGS  (this is the only part you normally need to change)
# =====================================================================
QUICK_TEST = False        # True = tiny run just to check the code works

# How many training sentences to use. None = all of them (about 65,000).
# On a computer WITHOUT a GPU, the full data is very slow.
# 10000 is a good choice for CPU. Use the SAME number in all 3 scripts
# so the comparison is fair.
NUM_TRAIN_EXAMPLES = 10000

STUDENT_NAME = "distilbert-base-uncased"
EPOCHS = 3                # passes over the training data
BATCH_SIZE = 32
LEARNING_RATE = 5e-5
MAX_LENGTH = 128          # longest sentence in tokens (longer ones get cut)
DEV_SIZE = 2000           # sentences taken from train to draw the curves
SEED = 42
RESULTS_DIR = "results"

# Words used for the failure analysis
LONG_SENTENCE_WORDS = 25  # a sentence with at least this many words is "long"
NEGATION_WORDS = {"not", "no", "never", "nothing", "nobody", "none",
                  "neither", "nor", "nowhere", "without", "n't", "cannot"}
CONTRAST_WORDS = {"but", "however", "although", "though", "yet", "despite"}
OVERCONFIDENT = 0.9       # a wrong answer given with >90% confidence


# =====================================================================
# STEP 0: basic setup
# =====================================================================
def set_seed(seed):
    # Make the run repeatable (same random numbers every time)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if QUICK_TEST:
    NUM_TRAIN_EXAMPLES, DEV_SIZE, EPOCHS = 1000, 300, 1


# =====================================================================
# STEP 1: load the data
# =====================================================================
def load_data():
    # SST-2 has a "train" part and a "validation" part.
    # The official test labels are hidden, so:
    #   - we use the official "validation" part as our TEST set
    #   - we take DEV_SIZE sentences out of "train" as our DEV set
    #     (used to draw curves and spot overfitting)
    raw = load_dataset("nyu-mll/glue", "sst2")
    train_all = raw["train"].shuffle(seed=SEED)
    dev = train_all.select(range(DEV_SIZE))
    train = train_all.select(range(DEV_SIZE, len(train_all)))
    if NUM_TRAIN_EXAMPLES is not None:
        train = train.select(range(min(NUM_TRAIN_EXAMPLES, len(train))))
    test = raw["validation"]
    if QUICK_TEST:
        test = test.select(range(300))
    print(f"Train: {len(train)}  Dev: {len(dev)}  Test: {len(test)}")
    return train, dev, test


def make_loader(dataset, tokenizer, shuffle):
    # Turns a batch of sentences into token numbers the model understands
    def collate(batch):
        sentences = [example["sentence"] for example in batch]
        labels = torch.tensor([example["label"] for example in batch])
        tokens = tokenizer(sentences, padding=True, truncation=True,
                           max_length=MAX_LENGTH, return_tensors="pt")
        return tokens["input_ids"], tokens["attention_mask"], labels
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle,
                      collate_fn=collate)


# =====================================================================
# STEP 2: the loss function (baseline = normal cross-entropy)
# =====================================================================
def compute_loss(model, input_ids, mask, labels):
    logits = model(input_ids=input_ids, attention_mask=mask).logits
    ce_loss = F.cross_entropy(logits, labels)
    # Returns (loss to train on, cross-entropy part for the curves).
    # In the baseline these two are the same thing.
    return ce_loss, ce_loss


# =====================================================================
# STEP 3: evaluation (accuracy, loss, and the predicted probabilities)
# =====================================================================
@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    total_loss, all_probs, all_labels = 0.0, [], []
    for input_ids, mask, labels in loader:
        input_ids, mask, labels = input_ids.to(DEVICE), mask.to(DEVICE), labels.to(DEVICE)
        logits = model(input_ids=input_ids, attention_mask=mask).logits
        total_loss += F.cross_entropy(logits, labels, reduction="sum").item()
        all_probs.append(F.softmax(logits, dim=-1).cpu())
        all_labels.append(labels.cpu())
    probs = torch.cat(all_probs)
    labels = torch.cat(all_labels)
    accuracy = (probs.argmax(dim=-1) == labels).float().mean().item()
    return total_loss / len(labels), accuracy, probs, labels


# =====================================================================
# STEP 4: our own training loop (no Hugging Face Trainer)
# =====================================================================
def train_model(model, train_loader, dev_loader, loss_function, lr, epochs):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    # Learning rate warms up for the first 10% of steps, then goes down to 0
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

    history = {"batch_loss": [], "train_ce": [], "dev_loss": [], "dev_acc": []}
    for epoch in range(1, epochs + 1):
        model.train()
        ce_sum = 0.0
        for step, (input_ids, mask, labels) in enumerate(train_loader, start=1):
            input_ids, mask, labels = input_ids.to(DEVICE), mask.to(DEVICE), labels.to(DEVICE)

            loss, ce_part = loss_function(model, input_ids, mask, labels)  # forward pass
            optimizer.zero_grad()
            loss.backward()                                                # backward pass
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)       # avoid huge steps
            optimizer.step()
            scheduler.step()

            history["batch_loss"].append(loss.item())
            ce_sum += ce_part.item()
            if step % 50 == 0:
                print(f"  epoch {epoch}  step {step}/{len(train_loader)}  loss {loss.item():.4f}")

        # At the end of every epoch, check the dev set (to spot overfitting)
        dev_loss, dev_acc, _, _ = evaluate(model, dev_loader)
        history["train_ce"].append(ce_sum / len(train_loader))
        history["dev_loss"].append(dev_loss)
        history["dev_acc"].append(dev_acc)
        print(f"Epoch {epoch}: train CE {history['train_ce'][-1]:.4f} | "
              f"dev loss {dev_loss:.4f} | dev acc {dev_acc:.4f}")
    return history


# =====================================================================
# STEP 5: failure analysis (where does the model break?)
# =====================================================================
def expected_calibration_error(confidence, correct, bins=10):
    # How far the model's confidence is from its real accuracy.
    # 0 = perfectly calibrated. Larger = over- or under-confident.
    ece = 0.0
    edges = np.linspace(0, 1, bins + 1)
    for low, high in zip(edges[:-1], edges[1:]):
        in_bin = (confidence > low) & (confidence <= high)
        if in_bin.any():
            ece += in_bin.mean() * abs(correct[in_bin].mean() - confidence[in_bin].mean())
    return float(ece)


def analyze_failures(sentences, probs, labels, run_name):
    probs, labels = probs.numpy(), labels.numpy()
    preds = probs.argmax(axis=1)
    confidence = probs.max(axis=1)
    correct = preds == labels

    # SST-2 sentences are already split into words ("does n't"), so split() works
    words = [s.lower().split() for s in sentences]
    is_long = np.array([len(w) >= LONG_SENTENCE_WORDS for w in words])
    has_negation = np.array([any(x in NEGATION_WORDS or x.endswith("n't") for x in w) for w in words])
    has_contrast = np.array([any(x in CONTRAST_WORDS for x in w) for w in words])

    groups = {
        "all": np.ones(len(labels), dtype=bool),
        "long": is_long,
        "short": ~is_long,
        "negation": has_negation,
        "no_negation": ~has_negation,
        "contrast": has_contrast,
        "no_contrast": ~has_contrast,
        "negation_and_contrast": has_negation & has_contrast,
    }
    report = {}
    print(f"\n--- Failure analysis: {run_name} ---")
    print(f"{'group':<24}{'count':>7}{'accuracy':>10}")
    for name, mask in groups.items():
        count = int(mask.sum())
        acc = float(correct[mask].mean()) if count > 0 else None
        report[name] = {"count": count, "accuracy": acc}
        print(f"{name:<24}{count:>7}{(acc if acc is not None else float('nan')):>10.4f}")

    wrong = ~correct
    overconfident = wrong & (confidence > OVERCONFIDENT)
    report["confidence"] = {
        "avg_confidence_when_correct": float(confidence[correct].mean()),
        "avg_confidence_when_wrong": float(confidence[wrong].mean()) if wrong.any() else None,
        "num_wrong": int(wrong.sum()),
        "num_overconfident_wrong": int(overconfident.sum()),
        "ECE": expected_calibration_error(confidence, correct),
    }
    print("Confidence:", report["confidence"])

    # Save every wrong sentence so you can read them yourself
    path = os.path.join(RESULTS_DIR, f"{run_name}_wrong_examples.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["sentence", "true_label", "predicted", "confidence",
                         "long", "negation", "contrast"])
        for i in np.where(wrong)[0]:
            writer.writerow([sentences[i], labels[i], preds[i], round(float(confidence[i]), 4),
                             bool(is_long[i]), bool(has_negation[i]), bool(has_contrast[i])])
    return report


# =====================================================================
# STEP 6: draw the training curves
# =====================================================================
def plot_curves(history, run_name):
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4))

    # Left: loss of every batch, smoothed so it is easier to read
    losses = np.array(history["batch_loss"])
    window = min(50, len(losses))
    smooth = np.convolve(losses, np.ones(window) / window, mode="valid")
    left.plot(smooth)
    left.set_title("Training loss per batch (smoothed)")
    left.set_xlabel("step")
    left.set_ylabel("loss")

    # Right: train vs dev loss per epoch. If dev goes UP while train goes DOWN -> overfitting
    epochs = range(1, len(history["dev_loss"]) + 1)
    right.plot(epochs, history["train_ce"], "o-", label="train cross-entropy")
    right.plot(epochs, history["dev_loss"], "o-", label="dev cross-entropy")
    right.set_xlabel("epoch")
    right.set_ylabel("loss")
    right2 = right.twinx()
    right2.plot(epochs, history["dev_acc"], "s--", color="green", label="dev accuracy")
    right2.set_ylabel("accuracy")
    right.legend(loc="upper left")
    right2.legend(loc="upper right")
    right.set_title("Train vs dev (overfitting check)")

    fig.suptitle(run_name)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, f"{run_name}_curves.png"))
    plt.close(fig)


# =====================================================================
# MAIN: run all the steps in order
# =====================================================================
def main():
    set_seed(SEED)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print("Using device:", DEVICE)

    # 1. Data
    tokenizer = AutoTokenizer.from_pretrained(STUDENT_NAME)
    train, dev, test = load_data()
    train_loader = make_loader(train, tokenizer, shuffle=True)
    dev_loader = make_loader(dev, tokenizer, shuffle=False)
    test_loader = make_loader(test, tokenizer, shuffle=False)

    # 2. Model
    model = AutoModelForSequenceClassification.from_pretrained(STUDENT_NAME, num_labels=2).to(DEVICE)

    # 3. Train
    print("\nTraining the BASELINE student...")
    history = train_model(model, train_loader, dev_loader, compute_loss, LEARNING_RATE, EPOCHS)

    # 4. Test + failure analysis
    test_loss, test_acc, probs, labels = evaluate(model, test_loader)
    print(f"\nTEST accuracy: {test_acc:.4f}   TEST loss: {test_loss:.4f}")
    analysis = analyze_failures(test["sentence"], probs, labels, "baseline")

    # 5. Save
    plot_curves(history, "baseline")
    results = {"method": "baseline fine-tuning", "test_accuracy": test_acc,
               "test_loss": test_loss, "history": history, "analysis": analysis,
               "settings": {"epochs": EPOCHS, "lr": LEARNING_RATE,
                            "num_train": len(train), "quick_test": QUICK_TEST}}
    with open(os.path.join(RESULTS_DIR, "baseline_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nDone! Results saved in the '{RESULTS_DIR}' folder.")


if __name__ == "__main__":
    main()
