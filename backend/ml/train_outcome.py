"""
NyayaPredict — Legal Judgment Outcome Classifier (InLegalBERT Fine-Tuning Pipeline)
Fine-tunes 'law-ai/InLegalBERT' on authentic Indian Court judgments with PyTorch & CUDA.
Saves:
  1. Best Model Checkpoint (Transformers weights & config)
  2. Training & Validation Loss/F1 Curves (PNG Plots)
  3. ROC Curve & Confusion Matrix (PNG Plots)
  4. Comprehensive Evaluation Metrics (JSON)
  5. Sample Test Predictions with Probabilities (CSV)
"""

import os
import sys

# Environment flags (Bypass TF warnings and HuggingFace symlink warnings)
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["USE_TORCH"] = "1"
os.environ["USE_TF"] = "0"

import time
import json
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve, auc,
    classification_report, confusion_matrix
)
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup
)
from torch.optim import AdamW

# Matplotlib headless backend for clean plot saving
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Windows UTF-8 fix
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# Paths & Directories
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data", "raw", "nyaya_extracted", "binary_dev", "binary_dev")
MODEL_OUT_DIR = os.path.join(BASE_DIR, "ml", "saved_models", "inlegalbert_outcome")
PLOTS_DIR = os.path.join(MODEL_OUT_DIR, "plots")
METRICS_DIR = os.path.join(MODEL_OUT_DIR, "metrics")

os.makedirs(MODEL_OUT_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(METRICS_DIR, exist_ok=True)

# Hyperparameters (Optimized for 4GB VRAM / GTX 1650)
MODEL_NAME = "law-ai/InLegalBERT"
MAX_LENGTH = 512
BATCH_SIZE = 8
GRADIENT_ACCUMULATION_STEPS = 2   # Effective batch size = 16
EPOCHS = 3
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.10


class LegalCaseDataset(Dataset):
    """PyTorch Dataset for Indian Court Judgments."""
    def __init__(self, texts, labels, tokenizer, max_len=512):
        self.texts = list(texts)
        self.labels = list(labels)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = int(self.labels[idx])

        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_len,
            padding="max_length",
            return_tensors="pt"
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label": torch.tensor(label, dtype=torch.long),
            "raw_text": text[:200]
        }


def find_dataset():
    """Locates the largest available CJPE judgment dataset (50,000+ cases)."""
    candidates = [
        os.path.join(DATA_DIR, "CJPE_ext_SCI_HCs_Tribunals_daily_orders_dev.csv"),
        os.path.join(DATA_DIR, "CJPE_ext_SCI_HCs_Tribunals_dev.csv"),
        os.path.join(DATA_DIR, "CJPE_ext_SCI_HCs_dev.csv"),
        os.path.join(DATA_DIR, "CJPE_ext_SCI_dev_wo_RoD.csv"),
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"No CJPE CSV found in {DATA_DIR}")


def load_and_clean_data(csv_path, max_samples=50000):
    """Loads and preprocesses judgment texts and binary labels (at least 50,000 cases)."""
    print(f"[1/6] Loading dataset from: {os.path.basename(csv_path)} ...")
    start_t = time.time()

    df = pd.read_csv(csv_path, usecols=['text', 'label'], encoding='utf-8', encoding_errors='replace')
    df = df.dropna(subset=['text', 'label'])
    df['label'] = pd.to_numeric(df['label'], errors='coerce')
    df = df.dropna(subset=['label'])
    df['label'] = df['label'].astype(int)
    df = df[df['label'].isin([0, 1])]

    df['text'] = df['text'].astype(str)
    df = df[df['text'].str.len() > 50]

    total_found = len(df)
    if max_samples and total_found > max_samples:
        df = df.sample(n=max_samples, random_state=42).reset_index(drop=True)
        print(f"  Sampled {len(df):,} cases (from {total_found:,} total) for training.")
    else:
        print(f"  Loaded {len(df):,} authentic cases.")

    print(f"  Class Balance: Dismissed (0) = {(df['label']==0).sum():,} | Allowed (1) = {(df['label']==1).sum():,}")
    print(f"  Load Time: {time.time() - start_t:.2f}s")
    return df


def evaluate(model, dataloader, device, desc="[Val]"):
    """Evaluates the model on validation or test DataLoader with live progress."""
    model.eval()
    all_preds = []
    all_probs = []
    all_labels = []
    all_snippets = []
    total_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(dataloader, desc=desc, dynamic_ncols=True, leave=False)
    with torch.no_grad():
        for batch in pbar:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss
                logits = outputs.logits

            total_loss += loss.item() * input_ids.size(0)
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            preds = torch.argmax(logits, dim=1).cpu().numpy()

            correct += (preds == labels.cpu().numpy()).sum()
            total += labels.size(0)

            all_preds.extend(preds)
            all_probs.extend(probs)
            all_labels.extend(labels.cpu().numpy())
            all_snippets.extend(batch.get("raw_text", [""] * len(labels)))

            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "acc": f"{100.0 * correct / total:.2f}%"
            })

    avg_loss = total_loss / len(dataloader.dataset)
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    roc_auc = roc_auc_score(all_labels, all_probs)

    return {
        "loss": avg_loss,
        "accuracy": acc,
        "f1": f1,
        "roc_auc": roc_auc,
        "preds": all_preds,
        "probs": all_probs,
        "labels": all_labels,
        "snippets": all_snippets
    }


def save_plots_and_metrics(history, test_metrics):
    """Generates and saves publication-quality evaluation curves and metrics."""
    print(f"\n[Saving Visualizations & Metrics] -> {MODEL_OUT_DIR} ...")

    # 1. Training & Validation Loss / F1 Curves
    epochs_range = list(range(1, len(history["train_loss"]) + 1))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Loss Curve
    ax1.plot(epochs_range, history["train_loss"], 'o-', color='#3B82F6', label='Train Loss', linewidth=2)
    ax1.plot(epochs_range, history["val_loss"], 's--', color='#EF4444', label='Val Loss', linewidth=2)
    ax1.set_title('InLegalBERT Training & Validation Loss', fontsize=13, fontweight='bold')
    ax1.set_xlabel('Epoch', fontsize=11)
    ax1.set_ylabel('Cross-Entropy Loss', fontsize=11)
    ax1.legend(fontsize=11)
    ax1.grid(True, linestyle=':', alpha=0.6)

    # Validation Accuracy & F1 Curve
    ax2.plot(epochs_range, [acc * 100 for acc in history["val_acc"]], 'o-', color='#10B981', label='Val Accuracy (%)', linewidth=2)
    ax2.plot(epochs_range, [f1 * 100 for f1 in history["val_f1"]], '^-', color='#F59E0B', label='Val F1-Score (%)', linewidth=2)
    ax2.set_title('InLegalBERT Validation Performance', fontsize=13, fontweight='bold')
    ax2.set_xlabel('Epoch', fontsize=11)
    ax2.set_ylabel('Score (%)', fontsize=11)
    ax2.legend(fontsize=11)
    ax2.grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout()
    loss_curve_path = os.path.join(PLOTS_DIR, "learning_curves.png")
    plt.savefig(loss_curve_path, dpi=300)
    plt.close()
    print(f"  -> Saved Learning Curves: {loss_curve_path}")

    # 2. ROC-AUC Curve
    fpr, tpr, _ = roc_curve(test_metrics["labels"], test_metrics["probs"])
    roc_score = auc(fpr, tpr)

    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, color='#6366F1', lw=2.5, label=f'InLegalBERT ROC (AUC = {roc_score:.4f})')
    plt.plot([0, 1], [0, 1], color='#94A3B8', lw=1.5, linestyle='--', label='Random Chance (AUC = 0.5000)')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (1 - Specificity)', fontsize=11)
    plt.ylabel('True Positive Rate (Sensitivity / Recall)', fontsize=11)
    plt.title('Receiver Operating Characteristic (ROC) Curve', fontsize=13, fontweight='bold')
    plt.legend(loc="lower right", fontsize=11)
    plt.grid(True, linestyle=':', alpha=0.6)
    
    roc_curve_path = os.path.join(PLOTS_DIR, "roc_curve.png")
    plt.savefig(roc_curve_path, dpi=300)
    plt.close()
    print(f"  -> Saved ROC Curve: {roc_curve_path}")

    # 3. Confusion Matrix Plot
    cm = confusion_matrix(test_metrics["labels"], test_metrics["preds"])
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Test Set Confusion Matrix', fontsize=13, fontweight='bold')
    plt.colorbar()
    classes = ["Dismissed (0)", "Allowed (1)"]
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, fontsize=10)
    plt.yticks(tick_marks, classes, fontsize=10)

    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                     horizontalalignment="center",
                     color="white" if cm[i, j] > thresh else "black",
                     fontsize=12, fontweight='bold')

    plt.ylabel('True Verdict', fontsize=11)
    plt.xlabel('Predicted Verdict', fontsize=11)
    plt.tight_layout()
    cm_path = os.path.join(PLOTS_DIR, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=300)
    plt.close()
    print(f"  -> Saved Confusion Matrix: {cm_path}")

    # 4. Save JSON Metrics Summary
    summary_data = {
        "model_architecture": "law-ai/InLegalBERT",
        "training_history": history,
        "test_metrics": {
            "accuracy": float(test_metrics["accuracy"]),
            "precision": float(precision_score(test_metrics["labels"], test_metrics["preds"], zero_division=0)),
            "recall": float(recall_score(test_metrics["labels"], test_metrics["preds"], zero_division=0)),
            "f1_score": float(test_metrics["f1"]),
            "roc_auc": float(test_metrics["roc_auc"]),
            "confusion_matrix": cm.tolist()
        }
    }
    json_path = os.path.join(METRICS_DIR, "training_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2)
    print(f"  -> Saved Metrics JSON: {json_path}")

    # 5. Save Sample Test Predictions CSV
    sample_df = pd.DataFrame({
        "actual_label": ["Allowed" if l == 1 else "Dismissed" for l in test_metrics["labels"][:100]],
        "predicted_label": ["Allowed" if p == 1 else "Dismissed" for p in test_metrics["preds"][:100]],
        "win_probability_percent": [round(float(pr) * 100, 2) for pr in test_metrics["probs"][:100]],
        "case_snippet": test_metrics["snippets"][:100]
    })
    preds_csv_path = os.path.join(METRICS_DIR, "sample_test_predictions.csv")
    sample_df.to_csv(preds_csv_path, index=False, encoding='utf-8')
    print(f"  -> Saved Predictions CSV: {preds_csv_path}")


def train_inlegalbert():
    print("=" * 72)
    print("   NyayaPredict — InLegalBERT Legal Outcome Classifier Fine-Tuning   ")
    print("=" * 72)

    # 1. Device Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] Target: {str(device).upper()}")
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"[Device] GPU: {gpu_name} ({vram_gb:.2f} GB VRAM) — Mixed Precision FP16 Enabled")

    # 2. Data Loading & Stratified Split
    dataset_path = find_dataset()
    df = load_and_clean_data(dataset_path)

    print("\n[2/6] Preparing Stratified 80/10/10 Split ...")
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        df['text'], df['label'], test_size=0.10, random_state=42, stratify=df['label']
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.1111, random_state=42, stratify=y_train_val
    )

    print(f"  Train Set      : {len(X_train):,} cases")
    print(f"  Validation Set : {len(X_val):,} cases")
    print(f"  Test Set       : {len(X_test):,} cases")

    # 3. Tokenizer & DataLoaders
    print(f"\n[3/6] Loading Tokenizer ({MODEL_NAME}) ...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    except Exception:
        print(f"  [Fallback] Falling back to 'nlpaueb/legal-bert-base-uncased'...")
        tokenizer = AutoTokenizer.from_pretrained("nlpaueb/legal-bert-base-uncased")

    train_dataset = LegalCaseDataset(X_train, y_train, tokenizer, MAX_LENGTH)
    val_dataset = LegalCaseDataset(X_val, y_val, tokenizer, MAX_LENGTH)
    test_dataset = LegalCaseDataset(X_test, y_test, tokenizer, MAX_LENGTH)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, pin_memory=torch.cuda.is_available())
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # 4. Model Architecture Setup
    print(f"\n[4/6] Initializing InLegalBERT Sequence Classifier ...")
    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_NAME,
            num_labels=2,
            id2label={0: "Dismissed", 1: "Allowed"},
            label2id={"Dismissed": 0, "Allowed": 1},
            use_safetensors=True
        )
    except Exception as e:
        print(f"  [Notice] Initializing with fallback weights ({e})...")
        model = AutoModelForSequenceClassification.from_pretrained(
            "nlpaueb/legal-bert-base-uncased",
            num_labels=2,
            id2label={0: "Dismissed", 1: "Allowed"},
            label2id={"Dismissed": 0, "Allowed": 1},
            use_safetensors=True
        )

    model.to(device)

    # 5. Optimizer & Learning Rate Scheduler
    total_steps = (len(train_loader) // GRADIENT_ACCUMULATION_STEPS) * EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)

    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))

    print(f"  Total Optimization Steps : {total_steps:,}")
    print(f"  Warmup Steps             : {warmup_steps:,}")

    # 6. Training Loop
    print("\n[5/6] Starting Fine-Tuning Loop ...")
    best_val_f1 = -1.0
    start_train_time = time.time()

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_acc": [],
        "val_f1": [],
        "val_roc_auc": []
    }

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        train_correct = 0
        train_total = 0
        optimizer.zero_grad()
        epoch_start = time.time()

        train_pbar = tqdm(train_loader, desc=f"Epoch [{epoch}/{EPOCHS}] Train", dynamic_ncols=True, leave=True)
        for step, batch in enumerate(train_pbar, 1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss / GRADIENT_ACCUMULATION_STEPS
                logits = outputs.logits

            scaler.scale(loss).backward()
            running_loss += loss.item() * GRADIENT_ACCUMULATION_STEPS

            preds = torch.argmax(logits, dim=1)
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)

            if step % GRADIENT_ACCUMULATION_STEPS == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()

            # Live updates on every step
            cur_avg_loss = running_loss / step
            cur_train_acc = (train_correct / train_total) * 100.0
            train_pbar.set_postfix({
                "loss": f"{cur_avg_loss:.4f}",
                "acc": f"{cur_train_acc:.2f}%",
                "lr": f"{scheduler.get_last_lr()[0]:.2e}"
            })

        epoch_train_loss = running_loss / len(train_loader)
        epoch_train_acc = (train_correct / train_total) * 100.0

        # Evaluate on Validation split with live progress bar
        val_metrics = evaluate(model, val_loader, device, desc=f"Epoch [{epoch}/{EPOCHS}] Val")
        epoch_time = time.time() - epoch_start

        # Record history for plotting
        history["train_loss"].append(float(epoch_train_loss))
        history["val_loss"].append(float(val_metrics['loss']))
        history["val_acc"].append(float(val_metrics['accuracy']))
        history["val_f1"].append(float(val_metrics['f1']))
        history["val_roc_auc"].append(float(val_metrics['roc_auc']))

        print(f"\n  [Epoch {epoch} Summary] Train Loss: {epoch_train_loss:.4f} | Train Acc: {epoch_train_acc:.2f}% | Val Loss: {val_metrics['loss']:.4f} | Val Acc: {val_metrics['accuracy']*100:.2f}% | Val F1: {val_metrics['f1']*100:.2f}% | Val ROC-AUC: {val_metrics['roc_auc']:.4f} ({epoch_time:.1f}s)")

        # Save Best Model Checkpoint
        if val_metrics['f1'] > best_val_f1:
            best_val_f1 = val_metrics['f1']
            print(f"  --> [Checkpoint] New Best Validation F1 ({best_val_f1*100:.2f}%) -> Saving Model Weights & Tokenizer to {MODEL_OUT_DIR}...\n")
            model.save_pretrained(MODEL_OUT_DIR)
            tokenizer.save_pretrained(MODEL_OUT_DIR)
        else:
            print()

    print(f"\n[Training Complete] Total Time: {(time.time() - start_train_time) / 60:.2f} minutes")

    # 7. Final Evaluation on Held-Out Test Set
    print("\n[6/6] Final Benchmark on Held-Out Test Split ...")
    best_model = AutoModelForSequenceClassification.from_pretrained(MODEL_OUT_DIR, use_safetensors=True).to(device)
    test_metrics = evaluate(best_model, test_loader, device)

    print("\n" + "=" * 55)
    print("        INLEGALBERT HELD-OUT TEST METRICS       ")
    print("=" * 55)
    print(f"  Accuracy  : {test_metrics['accuracy'] * 100:.2f}%")
    print(f"  Precision : {precision_score(test_metrics['labels'], test_metrics['preds'], zero_division=0) * 100:.2f}%")
    print(f"  Recall    : {recall_score(test_metrics['labels'], test_metrics['preds'], zero_division=0) * 100:.2f}%")
    print(f"  F1-Score  : {test_metrics['f1'] * 100:.2f}%")
    print(f"  ROC-AUC   : {test_metrics['roc_auc']:.4f}")
    print("=" * 55)
    print("\nClassification Report:\n", classification_report(test_metrics['labels'], test_metrics['preds'], target_names=["Dismissed (0)", "Allowed (1)"]))
    print("=" * 72)

    # 8. Generate & Save All Plots & Metrics
    save_plots_and_metrics(history, test_metrics)


if __name__ == "__main__":
    train_inlegalbert()
