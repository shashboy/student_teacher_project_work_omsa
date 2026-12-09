"""
=====================================================================
 SCRIPT 2 of 3 :  LOGIT DISTILLATION  (teacher BERT -> student DistilBERT)
=====================================================================

WHAT THIS SCRIPT DOES
  1. Downloads the SST-2 dataset (movie review sentences).
  2. Makes the TEACHER: fine-tunes BERT-base on the labels.
     The teacher is saved in a folder, so this only happens ONCE.
     Script 3 reuses the same teacher automatically.
  3. Trains DistilBERT STUDENTS. Each student learns from:
       - the true labels            (normal cross-entropy loss)
       - the teacher's soft answers (KL divergence with a temperature T)
     Total loss = (1 - ALPHA) * cross_entropy  +  ALPHA * T^2 * KL
  4. Repeats this for every temperature in TEMPERATURES and every
     weighting in ALPHAS (for example T = 1, 2, 4, 8 and ALPHA = 0.5, 0.9).
  5. Tests every student and looks at WHERE it fails (long sentences,
     negation, contrast "but" sentences, overconfident mistakes).

HOW TO RUN (step by step)
  Step 1. Install the packages once (in a terminal):
              pip install torch transformers datasets matplotlib numpy
  Step 2. Quick test first: set QUICK_TEST = True below, then run:
              python 2_logit_distillation.py
  Step 3. Set QUICK_TEST = False and run it again for the real results.
          (Use the same NUM_TRAIN_EXAMPLES as in script 1.)
  Step 4. Open the "results" folder:
              teacher_results.json            -> how good the teacher is
              kd_T4_a0.5_results.json         -> one file per student (T=4, ALPHA=0.5 ...)
              kd_T4_a0.5_curves.png           -> its training curves
              kd_T4_a0.5_wrong_examples.csv   -> sentences it got wrong
              kd_summary.json / kd_summary.png -> all students side by side

NOTE: 8 students (4 temperatures x 2 alphas) takes a while.
To go faster, use fewer values, e.g. ALPHAS = [0.5].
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
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =====================================================================
# SETTINGS  (this is the only part you normally need to change)
# =====================================================================
QUICK_TEST = False
NUM_TRAIN_EXAMPLES = 10000   # same as in script 1. None = all (~65,000)

TEACHER_NAME = "bert-base-uncased"
STUDENT_NAME = "distilbert-base-uncased"

TEMPERATURES = [1, 2, 4, 8]  # how much the teacher's answers are "softened"
ALPHAS = [0.5, 0.9]          # weight of the distillation loss (0 = labels only, 1 = teacher only)

EPOCHS = 3                   # student epochs (same as baseline)
TEACHER_EPOCHS = 2
BATCH_SIZE = 32
LEARNING_RATE = 5e-5         # student learning rate
TEACHER_LR = 2e-5            # BERT-base likes a smaller learning rate
MAX_LENGTH = 128
DEV_SIZE = 2000
SEED = 42
RESULTS_DIR = "results"

LONG_SENTENCE_WORDS = 25
NEGATION_WORDS = {"not", "no", "never", "nothing", "nobody", "none",
                  "neither", "nor", "nowhere", "without", "n't", "cannot"}
CONTRAST_WORDS = {"but", "however", "although", "though", "yet", "despite"}
OVERCONFIDENT = 0.9


# =====================================================================
# STEP 0: basic setup
# =====================================================================
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if QUICK_TEST:
    NUM_TRAIN_EXAMPLES, DEV_SIZE, EPOCHS, TEACHER_EPOCHS = 1000, 300, 1, 1
# The teacher folder name includes the data size, so a quick-test teacher
# is never mixed up with the real one. Script 3 uses the same name.
TEACHER_DIR = f"teacher_bert_{'quick' if QUICK_TEST else NUM_TRAIN_EXAMPLES}"


# =====================================================================
# STEP 1: load the data (same split as script 1)
# =====================================================================
def load_data():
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
    # BERT and DistilBERT use the SAME vocabulary, so one tokenizer works for both.
    # If the dataset has a "teacher_logits" column, the loader also returns it.
    def collate(batch):
        sentences = [example["sentence"] for example in batch]
        labels = torch.tensor([example["label"] for example in batch])
        tokens = tokenizer(sentences, padding=True, truncation=True,
                           max_length=MAX_LENGTH, return_tensors="pt")
        items = [tokens["input_ids"], tokens["attention_mask"], labels]
        if "teacher_logits" in batch[0]:
            items.append(torch.tensor([example["teacher_logits"] for example in batch]))
        return items
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle, collate_fn=collate)


# =====================================================================
# STEP 2: loss functions
# =====================================================================
def cross_entropy_loss(model, input_ids, mask, labels):
    # Used to train the TEACHER (normal fine-tuning)
    logits = model(input_ids=input_ids, attention_mask=mask).logits
    ce = F.cross_entropy(logits, labels)
    return ce, ce


def make_distillation_loss(temperature, alpha):
    # Builds a loss function for one (temperature, alpha) setting
    def distillation_loss(model, input_ids, mask, labels, teacher_logits):
        student_logits = model(input_ids=input_ids, attention_mask=mask).logits

        # Part 1: normal loss against the true labels
        ce = F.cross_entropy(student_logits, labels)

        # Part 2: KL divergence between the softened teacher and student answers.
        # Dividing by T makes the probabilities "softer" (less 0/1 like).
        # Multiplying by T^2 keeps the gradient size similar for every T.
        student_soft = F.log_softmax(student_logits / temperature, dim=-1)
        teacher_soft = F.softmax(teacher_logits / temperature, dim=-1)
        kd = F.kl_div(student_soft, teacher_soft, reduction="batchmean") * temperature ** 2

        total = (1 - alpha) * ce + alpha * kd
        return total, ce
    return distillation_loss


# =====================================================================
# STEP 3: evaluation
# =====================================================================
@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    total_loss, all_probs, all_labels = 0.0, [], []
    for batch in loader:
        input_ids, mask, labels = [b.to(DEVICE) for b in batch[:3]]
        logits = model(input_ids=input_ids, attention_mask=mask).logits
        total_loss += F.cross_entropy(logits, labels, reduction="sum").item()
        all_probs.append(F.softmax(logits, dim=-1).cpu())
        all_labels.append(labels.cpu())
    probs = torch.cat(all_probs)
    labels = torch.cat(all_labels)
    accuracy = (probs.argmax(dim=-1) == labels).float().mean().item()
    return total_loss / len(labels), accuracy, probs, labels


@torch.no_grad()
def get_teacher_logits(teacher, dataset, tokenizer):
    # Runs the teacher ONCE over the training data and stores its raw answers.
    # Then every student run can reuse them -> much faster.
    teacher.eval()
    loader = make_loader(dataset, tokenizer, shuffle=False)
    all_logits = []
    for input_ids, mask, _ in loader:
        logits = teacher(input_ids=input_ids.to(DEVICE), attention_mask=mask.to(DEVICE)).logits
        all_logits.extend(logits.cpu().tolist())
    return all_logits


# =====================================================================
# STEP 4: our own training loop (no Hugging Face Trainer)
# =====================================================================
def train_model(model, train_loader, dev_loader, loss_function, lr, epochs):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

    history = {"batch_loss": [], "train_ce": [], "dev_loss": [], "dev_acc": []}
    for epoch in range(1, epochs + 1):
        model.train()
        ce_sum = 0.0
        for step, batch in enumerate(train_loader, start=1):
            batch = [b.to(DEVICE) for b in batch]

            loss, ce_part = loss_function(model, *batch)   # forward pass
            optimizer.zero_grad()
            loss.backward()                                 # backward pass
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            history["batch_loss"].append(loss.item())
            ce_sum += ce_part.item()
            if step % 50 == 0:
                print(f"  epoch {epoch}  step {step}/{len(train_loader)}  loss {loss.item():.4f}")

        dev_loss, dev_acc, _, _ = evaluate(model, dev_loader)
        history["train_ce"].append(ce_sum / len(train_loader))
        history["dev_loss"].append(dev_loss)
        history["dev_acc"].append(dev_acc)
        print(f"Epoch {epoch}: train CE {history['train_ce'][-1]:.4f} | "
              f"dev loss {dev_loss:.4f} | dev acc {dev_acc:.4f}")
    return history


# =====================================================================
# STEP 5: get the teacher (train it once, then load it from disk)
# =====================================================================
def get_teacher(train_loader, dev_loader):
    if os.path.exists(TEACHER_DIR):
        print(f"Loading the saved teacher from '{TEACHER_DIR}'")
        teacher = AutoModelForSequenceClassification.from_pretrained(TEACHER_DIR).to(DEVICE)
    else:
        print("\nNo saved teacher found -> training BERT-base teacher (only happens once)...")
        set_seed(SEED)
        teacher = AutoModelForSequenceClassification.from_pretrained(TEACHER_NAME, num_labels=2).to(DEVICE)
        history = train_model(teacher, train_loader, dev_loader, cross_entropy_loss,
                              TEACHER_LR, TEACHER_EPOCHS)
        plot_curves(history, "teacher")
        teacher.save_pretrained(TEACHER_DIR)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False    # the teacher is frozen, it never changes
    return teacher


# =====================================================================
# STEP 6: failure analysis (same as script 1)
# =====================================================================
def expected_calibration_error(confidence, correct, bins=10):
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
# STEP 7: plots
# =====================================================================
def plot_curves(history, run_name):
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4))

    losses = np.array(history["batch_loss"])
    window = min(50, len(losses))
    smooth = np.convolve(losses, np.ones(window) / window, mode="valid")
    left.plot(smooth)
    left.set_title("Training loss per batch (smoothed)")
    left.set_xlabel("step")
    left.set_ylabel("loss")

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


def plot_summary(summary, baseline_acc, teacher_acc):
    # One line per alpha: test accuracy for each temperature
    fig, ax = plt.subplots(figsize=(7, 4))
    for alpha in ALPHAS:
        accs = [summary[f"T{t}_a{alpha}"]["test_accuracy"] for t in TEMPERATURES]
        ax.plot(TEMPERATURES, accs, "o-", label=f"student, alpha={alpha}")
    ax.axhline(teacher_acc, color="black", linestyle="--", label="teacher (BERT-base)")
    if baseline_acc is not None:
        ax.axhline(baseline_acc, color="red", linestyle=":", label="baseline student")
    ax.set_xscale("log", base=2)
    ax.set_xticks(TEMPERATURES)
    ax.set_xticklabels(TEMPERATURES)
    ax.set_xlabel("temperature T")
    ax.set_ylabel("test accuracy")
    ax.set_title("Logit distillation: effect of temperature and alpha")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "kd_summary.png"))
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

    # 2. Teacher: train or load, then test it
    teacher = get_teacher(train_loader, dev_loader)
    teacher_loss, teacher_acc, probs, labels = evaluate(teacher, test_loader)
    print(f"\nTEACHER test accuracy: {teacher_acc:.4f}")
    teacher_analysis = analyze_failures(test["sentence"], probs, labels, "teacher")
    with open(os.path.join(RESULTS_DIR, "teacher_results.json"), "w") as f:
        json.dump({"test_accuracy": teacher_acc, "test_loss": teacher_loss,
                   "analysis": teacher_analysis}, f, indent=2)

    # 3. Save the teacher's answers next to each training sentence
    print("\nComputing the teacher's answers for the training data (once)...")
    train_with_teacher = train.add_column("teacher_logits", get_teacher_logits(teacher, train, tokenizer))
    kd_train_loader = make_loader(train_with_teacher, tokenizer, shuffle=True)
    del teacher                      # free memory, we do not need it any more
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 4. Train one student for every (temperature, alpha) pair
    summary = {}
    for alpha in ALPHAS:
        for temperature in TEMPERATURES:
            run_name = f"kd_T{temperature}_a{alpha}"
            print(f"\n================ {run_name} ================")
            set_seed(SEED)           # every student starts from the same random state
            student = AutoModelForSequenceClassification.from_pretrained(STUDENT_NAME, num_labels=2).to(DEVICE)
            loss_fn = make_distillation_loss(temperature, alpha)
            history = train_model(student, kd_train_loader, dev_loader, loss_fn, LEARNING_RATE, EPOCHS)

            test_loss, test_acc, probs, labels = evaluate(student, test_loader)
            print(f"\nTEST accuracy ({run_name}): {test_acc:.4f}")
            analysis = analyze_failures(test["sentence"], probs, labels, run_name)
            plot_curves(history, run_name)

            result = {"method": "logit distillation", "temperature": temperature, "alpha": alpha,
                      "test_accuracy": test_acc, "test_loss": test_loss,
                      "history": history, "analysis": analysis}
            with open(os.path.join(RESULTS_DIR, f"{run_name}_results.json"), "w") as f:
                json.dump(result, f, indent=2)
            summary[f"T{temperature}_a{alpha}"] = {"test_accuracy": test_acc,
                                                   "ECE": analysis["confidence"]["ECE"]}
            del student

    # 5. Compare everything (baseline is read from script 1, if you ran it)
    baseline_acc = None
    baseline_file = os.path.join(RESULTS_DIR, "baseline_results.json")
    if os.path.exists(baseline_file):
        with open(baseline_file) as f:
            baseline_acc = json.load(f)["test_accuracy"]

    print("\n================ SUMMARY ================")
    print(f"Teacher (BERT-base): {teacher_acc:.4f}")
    if baseline_acc is not None:
        print(f"Baseline student:    {baseline_acc:.4f}")
    for name, r in summary.items():
        print(f"Student {name:<10}  acc {r['test_accuracy']:.4f}   ECE {r['ECE']:.4f}")
    best = max(summary, key=lambda k: summary[k]["test_accuracy"])
    print(f"Best setting: {best}  (use this T and alpha in script 3)")

    with open(os.path.join(RESULTS_DIR, "kd_summary.json"), "w") as f:
        json.dump({"teacher_accuracy": teacher_acc, "baseline_accuracy": baseline_acc,
                   "students": summary, "best": best}, f, indent=2)
    plot_summary(summary, baseline_acc, teacher_acc)
    print(f"\nDone! Results saved in the '{RESULTS_DIR}' folder.")


if __name__ == "__main__":
    main()
