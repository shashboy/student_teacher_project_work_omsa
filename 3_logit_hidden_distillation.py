"""
=====================================================================
 SCRIPT 3 of 3 :  LOGIT + HIDDEN-STATE DISTILLATION
=====================================================================

WHAT THIS SCRIPT DOES
  1. Downloads the SST-2 dataset (movie review sentences).
  2. Loads the BERT-base TEACHER saved by script 2.
     (If it does not exist yet, this script trains it, same as script 2.)
  3. Trains a DistilBERT STUDENT that learns from THREE things:
       - the true labels               (cross-entropy)
       - the teacher's soft answers    (KL divergence with temperature T)
       - the teacher's INSIDE layers   (hidden states, mean squared error)
     Total loss = (1 - ALPHA) * CE  +  ALPHA * T^2 * KL  +  HIDDEN_WEIGHT * MSE

     Which layers are matched?
       DistilBERT has 6 layers, BERT-base has 12, and both are 768 wide.
       So student layer 1 copies teacher layer 2, student layer 2 copies
       teacher layer 4, ... student layer 6 copies teacher layer 12.
       (See LAYER_MAP below. You can change it.)
  4. Tests the student and looks at WHERE it fails (long sentences,
     negation, contrast "but" sentences, overconfident mistakes).
  5. Prints a final table: teacher vs baseline vs logit KD vs this method.

HOW TO RUN (step by step)
  Step 1. Install the packages once (in a terminal):
              pip install torch transformers datasets matplotlib numpy
  Step 2. Best order: run script 1, then script 2, then this one.
          Look at the "Best setting" printed by script 2 and put that
          temperature and alpha into TEMPERATURE and ALPHA below.
  Step 3. Quick test first: set QUICK_TEST = True, then run:
              python 3_logit_hidden_distillation.py
  Step 4. Set QUICK_TEST = False and run it again for the real results.
  Step 5. Open the "results" folder:
              hidden_T4_a0.5_h1.0_results.json        -> all numbers
              hidden_T4_a0.5_h1.0_curves.png          -> training curves
              hidden_T4_a0.5_h1.0_wrong_examples.csv  -> sentences it got wrong
              final_comparison.json                   -> all methods side by side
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
NUM_TRAIN_EXAMPLES = 10000   # same as in scripts 1 and 2. None = all (~65,000)

TEACHER_NAME = "bert-base-uncased"
STUDENT_NAME = "distilbert-base-uncased"

TEMPERATURE = 4              # put the best T from script 2 here
ALPHA = 0.5                  # put the best alpha from script 2 here
HIDDEN_WEIGHTS = [1.0]       # weight of the hidden-state loss. Try e.g. [0.1, 1.0, 10.0]

# (student layer, teacher layer). Layer 0 is the word embeddings.
LAYER_MAP = [(1, 2), (2, 4), (3, 6), (4, 8), (5, 10), (6, 12)]

EPOCHS = 3
TEACHER_EPOCHS = 2
BATCH_SIZE = 32
LEARNING_RATE = 5e-5
TEACHER_LR = 2e-5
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
TEACHER_DIR = f"teacher_bert_{'quick' if QUICK_TEST else NUM_TRAIN_EXAMPLES}"  # same as script 2


# =====================================================================
# STEP 1: load the data (same split as scripts 1 and 2)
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
    # BERT and DistilBERT use the SAME vocabulary, so one tokenizer works for both
    def collate(batch):
        sentences = [example["sentence"] for example in batch]
        labels = torch.tensor([example["label"] for example in batch])
        tokens = tokenizer(sentences, padding=True, truncation=True,
                           max_length=MAX_LENGTH, return_tensors="pt")
        return tokens["input_ids"], tokens["attention_mask"], labels
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle, collate_fn=collate)


# =====================================================================
# STEP 2: loss functions
# =====================================================================
def cross_entropy_loss(model, input_ids, mask, labels):
    # Used only if the teacher has to be trained
    logits = model(input_ids=input_ids, attention_mask=mask).logits
    ce = F.cross_entropy(logits, labels)
    return ce, ce


def make_hidden_distillation_loss(teacher, temperature, alpha, hidden_weight):
    def hidden_distillation_loss(model, input_ids, mask, labels):
        # Ask both models for their answers AND their inside layers
        student_out = model(input_ids=input_ids, attention_mask=mask, output_hidden_states=True)
        with torch.no_grad():   # the teacher only gives answers, it does not learn
            teacher_out = teacher(input_ids=input_ids, attention_mask=mask, output_hidden_states=True)

        # Part 1: normal loss against the true labels
        ce = F.cross_entropy(student_out.logits, labels)

        # Part 2: logit distillation (same as script 2)
        student_soft = F.log_softmax(student_out.logits / temperature, dim=-1)
        teacher_soft = F.softmax(teacher_out.logits / temperature, dim=-1)
        kd = F.kl_div(student_soft, teacher_soft, reduction="batchmean") * temperature ** 2

        # Part 3: hidden-state distillation.
        # For each matched layer pair, the mean squared difference between the
        # student's and the teacher's vectors. Padding tokens are ignored.
        token_mask = mask.unsqueeze(-1).float()            # shape: batch x tokens x 1
        hidden = 0.0
        for s_layer, t_layer in LAYER_MAP:
            s_h = student_out.hidden_states[s_layer]
            t_h = teacher_out.hidden_states[t_layer]
            squared_error = ((s_h - t_h) ** 2) * token_mask
            hidden = hidden + squared_error.sum() / (token_mask.sum() * s_h.size(-1))
        hidden = hidden / len(LAYER_MAP)

        total = (1 - alpha) * ce + alpha * kd + hidden_weight * hidden
        return total, ce
    return hidden_distillation_loss


# =====================================================================
# STEP 3: evaluation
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
# STEP 5: get the teacher (load the one from script 2, or train it)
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
        p.requires_grad = False
    return teacher


# =====================================================================
# STEP 6: failure analysis (same as scripts 1 and 2)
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


# =====================================================================
# STEP 8: final comparison of all methods (uses files from scripts 1 and 2)
# =====================================================================
def load_json(name):
    path = os.path.join(RESULTS_DIR, name)
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


def final_comparison(my_runs):
    rows = {}   # method name -> analysis report
    teacher = load_json("teacher_results.json")
    if teacher:
        rows["teacher (BERT-base)"] = teacher["analysis"]
    baseline = load_json("baseline_results.json")
    if baseline:
        rows["1. baseline"] = baseline["analysis"]
    kd_summary = load_json("kd_summary.json")
    if kd_summary:
        best_kd = load_json(f"kd_{kd_summary['best']}_results.json")
        if best_kd:
            rows[f"2. logit KD ({kd_summary['best']})"] = best_kd["analysis"]
    for name, analysis in my_runs.items():
        rows[f"3. {name}"] = analysis

    groups = ["all", "long", "negation", "contrast", "negation_and_contrast"]
    print("\n================ FINAL COMPARISON (test accuracy per group) ================")
    print(f"{'method':<34}" + "".join(f"{g[:12]:>13}" for g in groups) + f"{'overconf.':>11}{'ECE':>8}")
    for method, a in rows.items():
        cells = "".join(f"{(a[g]['accuracy'] or 0):>13.4f}" for g in groups)
        conf = a["confidence"]
        print(f"{method:<34}{cells}{conf['num_overconfident_wrong']:>11}{conf['ECE']:>8.4f}")
    print("(overconf. = number of wrong answers given with more than 90% confidence)")

    with open(os.path.join(RESULTS_DIR, "final_comparison.json"), "w") as f:
        json.dump(rows, f, indent=2)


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

    # 2. Teacher
    teacher = get_teacher(train_loader, dev_loader)
    if load_json("teacher_results.json") is None:     # script 2 was not run -> test the teacher here
        t_loss, t_acc, probs, labels = evaluate(teacher, test_loader)
        t_analysis = analyze_failures(test["sentence"], probs, labels, "teacher")
        with open(os.path.join(RESULTS_DIR, "teacher_results.json"), "w") as f:
            json.dump({"test_accuracy": t_acc, "test_loss": t_loss, "analysis": t_analysis}, f, indent=2)

    # 3. Train one student for every hidden-state weight
    my_runs = {}
    for hidden_weight in HIDDEN_WEIGHTS:
        run_name = f"hidden_T{TEMPERATURE}_a{ALPHA}_h{hidden_weight}"
        print(f"\n================ {run_name} ================")
        set_seed(SEED)
        student = AutoModelForSequenceClassification.from_pretrained(STUDENT_NAME, num_labels=2).to(DEVICE)
        loss_fn = make_hidden_distillation_loss(teacher, TEMPERATURE, ALPHA, hidden_weight)
        history = train_model(student, train_loader, dev_loader, loss_fn, LEARNING_RATE, EPOCHS)

        # 4. Test + failure analysis
        test_loss, test_acc, probs, labels = evaluate(student, test_loader)
        print(f"\nTEST accuracy ({run_name}): {test_acc:.4f}")
        analysis = analyze_failures(test["sentence"], probs, labels, run_name)
        plot_curves(history, run_name)

        result = {"method": "logit + hidden-state distillation", "temperature": TEMPERATURE,
                  "alpha": ALPHA, "hidden_weight": hidden_weight, "layer_map": LAYER_MAP,
                  "test_accuracy": test_acc, "test_loss": test_loss,
                  "history": history, "analysis": analysis}
        with open(os.path.join(RESULTS_DIR, f"{run_name}_results.json"), "w") as f:
            json.dump(result, f, indent=2)
        my_runs[run_name] = analysis
        del student

    # 5. Compare with the other methods
    final_comparison(my_runs)
    print(f"\nDone! Results saved in the '{RESULTS_DIR}' folder.")


if __name__ == "__main__":
    main()
