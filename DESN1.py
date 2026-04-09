#!/usr/bin/env python
# coding: utf-8

"""
DESN_FEATUREATTENTION_multiclass_stable.py
Stable version with robust preprocessing to avoid NaNs and exploding states.

Put 'merged_dataset_labeled.csv' in same folder and run:
    python DESN_FEATUREATTENTION_multiclass_stable.py
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns
import random
import math
import joblib

# ---------------- Configuration ----------------
DATA_PATH = 'merged_with_labels.csv'   # make sure file present
LABEL_COL = 'AttackLabel'
FLOW_ID_COL = 'flow_id'     # optional (keeps code flexible)
TIMESTAMP_COL = 'timestamp' # optional
FEATURE_COLUMNS = None
SEQ_LEN = 30                # sequence length
RESERVOIR_SIZES = [50, 50, 50]
SPECTRAL_RADIUS = 0.7       # reduced from 0.9 -> 0.7 for stability
INPUT_SCALING = 0.5         # scale applied to Win
DROPOUT_PROB = 0.2
NUM_HEADS = 5               # must divide final reservoir size (50 % 5 == 0)
DIM_FEEDFORWARD = 256
BATCH_SIZE = 64
NUM_EPOCHS = 20
LR = 1e-3
WEIGHT_DECAY = 1e-5
GRAD_CLIP = 1.0
RANDOM_SEED = 42
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ---------------- Reproducibility ----------------
torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)

# ---------------- Dataset utilities ----------------
class SequenceDataset(Dataset):
    def __init__(self, sequences, labels):
        self.sequences = torch.tensor(sequences, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.sequences[idx], self.labels[idx]

def build_sequences_sliding(X, y, seq_len=SEQ_LEN):
    n_rows, n_features = X.shape
    if n_rows < seq_len:
        return np.empty((0, seq_len, n_features)), np.empty((0,))
    seqs = []
    seq_labels = []
    for i in range(n_rows - seq_len + 1):
        seqs.append(X[i:i+seq_len])
        seq_labels.append(y[i+seq_len-1])
    return np.stack(seqs), np.array(seq_labels)

def group_and_build_sequences(df, feature_cols, label_col, seq_len=SEQ_LEN):
    sequences = []
    labels = []
    if FLOW_ID_COL in df.columns:
        for _, gdf in df.groupby(FLOW_ID_COL):
            arr = gdf[feature_cols].values
            lab = gdf[label_col].astype(int).values
            if len(arr) < seq_len:
                continue
            s, l = build_sequences_sliding(arr, lab, seq_len=seq_len)
            if s.size:
                sequences.append(s)
                labels.append(l)
        if len(sequences) == 0:
            return np.empty((0, seq_len, len(feature_cols))), np.empty((0,))
        sequences = np.vstack(sequences)
        labels = np.concatenate(labels)
        return sequences, labels
    else:
        arr = df[feature_cols].values
        lab = df[label_col].astype(int).values
        return build_sequences_sliding(arr, lab, seq_len=seq_len)

def load_and_preprocess(data_path=DATA_PATH):
    assert os.path.exists(data_path), f"Data file not found at {data_path}"
    df = pd.read_csv(data_path)
    print(f"Raw rows loaded: {len(df)}")

    # ---------------------------
    # 1) CLEANING
    # ---------------------------

    # Replace inf with NaN
    df = df.replace([np.inf, -np.inf], np.nan)

    # 🔥 Drop columns that are fully NaN
    df = df.dropna(axis=1, how='all')

    # 🔥 Fill remaining NaNs with 0 (do NOT drop rows anymore)
    df = df.fillna(0)

    print(f"Rows after cleaning (NaN-filled, not dropped): {len(df)}")
    print("Columns dropped (all-NaN removed).")

    # ---------------------------
    # 2) ZERO-VARIANCE FILTER
    # ---------------------------

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    # Exclude LABEL, FLOW_ID, TIMESTAMP from feature candidates
    feature_candidates = [
        c for c in numeric_cols if c not in [LABEL_COL, FLOW_ID_COL, TIMESTAMP_COL]
    ]

    # Remove columns with zero variance
    stds = df[feature_candidates].std()
    good_features = stds[stds > 0].index.tolist()

    if len(good_features) == 0:
        raise ValueError("No numeric features with non-zero variance found.")

    feature_cols = FEATURE_COLUMNS if FEATURE_COLUMNS is not None else good_features

    print(f"Total usable feature columns: {len(feature_cols)}")

    # ---------------------------
    # 3) Outlier Clipping
    # ---------------------------

    qlow = df[feature_cols].quantile(0.001)
    qhigh = df[feature_cols].quantile(0.999)
    df[feature_cols] = df[feature_cols].clip(lower=qlow, upper=qhigh, axis=1)

    # ---------------------------
    # 4) Build sequences
    # ---------------------------

    sequences, seq_labels = group_and_build_sequences(
        df, feature_cols, LABEL_COL, seq_len=SEQ_LEN
    )

    if sequences.size == 0:
        raise ValueError("No sequences produced. Check seq_len or flow/timestamps.")

    print(f"Built {len(sequences)} sequences of length {SEQ_LEN}")

    # ---------------------------
    # 5) Train/Test Split
    # ---------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        sequences,
        seq_labels,
        test_size=0.2,
        stratify=seq_labels,
        random_state=RANDOM_SEED,
        shuffle=True
    )

    # ---------------------------
    # 6) Standardization
    # ---------------------------

    n_features = X_train.shape[2]
    scaler = StandardScaler()

    X_train_flat = X_train.reshape(-1, n_features)
    X_test_flat = X_test.reshape(-1, n_features)

    scaler.fit(X_train_flat)

    joblib.dump(scaler, "scaler.save")
    print("✅ Scaler saved for inference")


    X_train_scaled = scaler.transform(X_train_flat).reshape(-1, SEQ_LEN, n_features)
    X_test_scaled = scaler.transform(X_test_flat).reshape(-1, SEQ_LEN, n_features)

    # ---------------------------
    # 7) Label distribution print
    # ---------------------------

    uniq_train, cnts_train = np.unique(y_train, return_counts=True)
    uniq_test, cnts_test = np.unique(y_test, return_counts=True)

    print("Train sequences:", len(X_train_scaled), "Test sequences:", len(X_test_scaled))
    print("Train label distribution:", {int(k): int(v) for k, v in zip(uniq_train, cnts_train)})
    print("Test label distribution:", {int(k): int(v) for k, v in zip(uniq_test, cnts_test)})

    return X_train_scaled, X_test_scaled, y_train, y_test, feature_cols, scaler



# ---------------- Model components ----------------
class ESNLayer(nn.Module):
    def __init__(self, input_size, reservoir_size=50, spectral_radius=0.7, leak_rate=1.0, dropout_prob=DROPOUT_PROB, input_scaling=INPUT_SCALING):
        super(ESNLayer, self).__init__()
        self.input_size = input_size
        self.reservoir_size = reservoir_size
        self.leak_rate = leak_rate
        self.input_scaling = float(input_scaling)

        # Create fixed Win and W in numpy, then register as buffers
        Win = np.random.randn(reservoir_size, input_size) * 0.1 * self.input_scaling
        W = np.random.randn(reservoir_size, reservoir_size) * 0.1

        # Scale W for echo state property
        eigvals = np.linalg.eigvals(W)
        curr_radius = np.max(np.abs(eigvals)) if np.max(np.abs(eigvals)) != 0 else 1.0
        W = W * (spectral_radius / curr_radius)

        self.register_buffer('Win', torch.tensor(Win, dtype=torch.float32))
        self.register_buffer('W', torch.tensor(W, dtype=torch.float32))
        self.dropout = nn.Dropout(dropout_prob)

    def forward(self, x):
        # x: (batch, seq_len, input_size)
        batch_size, seq_len, _ = x.shape
        state = torch.zeros(batch_size, self.reservoir_size, device=x.device, dtype=torch.float32)
        states = []
        for t in range(seq_len):
            u = x[:, t, :]  # (batch, input_size)
            pre = torch.matmul(u, self.Win.t()) + torch.matmul(state, self.W.t())
            # stable tanh update
            new_state = torch.tanh(pre)
            # optional leak blending (here leak_rate default 1)
            state = (1.0 - self.leak_rate) * state + self.leak_rate * new_state
            # guard against NaN/infs
            if torch.isnan(state).any() or torch.isinf(state).any():
                # small clamp to keep numeric stable
                state = torch.clamp(state, -1e6, 1e6)
            states.append(state.unsqueeze(1))
        states = torch.cat(states, dim=1)
        states = self.dropout(states)
        return states

class DeepESN(nn.Module):
    def __init__(self, input_size, reservoir_sizes=RESERVOIR_SIZES, spectral_radius=SPECTRAL_RADIUS):
        super(DeepESN, self).__init__()
        layers = []
        in_size = input_size
        for rsize in reservoir_sizes:
            layers.append(ESNLayer(in_size, rsize, spectral_radius))
            in_size = rsize
        self.layers = nn.ModuleList(layers)
        self.output_size = reservoir_sizes[-1]

    def forward(self, x):
        out = x
        for layer in self.layers:
            out = layer(out)
        return out

class FeatureAttention(nn.Module):
    def __init__(self, feat_dim, hidden_dim=None):
        super(FeatureAttention, self).__init__()
        if hidden_dim is None:
            hidden_dim = max(32, feat_dim // 2)
        self.net = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, feat_dim)
        )
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        # x: (batch, seq_len, feat_dim)
        scores = self.net(x)
        weights = self.softmax(scores)  # softmax across feature dim
        return x * weights

class DESN_FEATUREATTENTION(nn.Module):
    def __init__(self, input_size, reservoir_sizes=RESERVOIR_SIZES, num_heads=NUM_HEADS, dim_feedforward=DIM_FEEDFORWARD, num_classes=3):
        super(DESN_FEATUREATTENTION, self).__init__()
        self.desn = DeepESN(input_size, reservoir_sizes=reservoir_sizes)
        feat_dim = self.desn.output_size
        self.feature_attn = FeatureAttention(feat_dim)
        self.classifier = nn.Sequential(
            nn.Linear(feat_dim, max(32, feat_dim // 2)),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(max(32, feat_dim // 2), num_classes)
        )

    def forward(self, x):
    # x: (batch, seq_len, input_size)
        x = self.desn(x)            # (batch, seq_len, feat_dim)
        x = self.feature_attn(x)    # feature-level attention

    # Take last time step (temporal summary from ESN)
        final = x[:, -1, :]         # (batch, feat_dim)

        logits = self.classifier(final)
        return logits


# ---------------- Training & Evaluation ----------------
def train_model(model, train_loader, criterion, optimizer, device, num_epochs=NUM_EPOCHS):
    model.train()
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
    for epoch in range(num_epochs):
        losses = []
        all_preds = []
        all_labels = []
        for sequences, labels in train_loader:
            sequences = sequences.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(sequences)                # (batch, num_classes)
            if torch.isnan(logits).any() or torch.isinf(logits).any():
                print("Warning: logits contain NaN/Inf; skipping batch")
                continue

            loss = criterion(logits, labels)
            if torch.isnan(loss) or torch.isinf(loss):
                print("Warning: loss is NaN/Inf; skipping batch")
                continue

            loss.backward()
            # gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()

            losses.append(float(loss.item()))
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.cpu().numpy().tolist())

        scheduler.step()
        if len(all_labels) == 0:
            print(f"Epoch {epoch+1}/{num_epochs} - no valid batches processed.")
            continue
        precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average='weighted', zero_division=0)
        acc = accuracy_score(all_labels, all_preds)
        print(f"Epoch {epoch+1}/{num_epochs} - Loss: {np.mean(losses):.6f} | Acc: {acc:.4f} | Prec: {precision:.4f} | Rec: {recall:.4f} | F1: {f1:.4f}")

from sklearn.metrics import classification_report

def evaluate_model(model, test_loader, device, num_classes):
    model.eval()
    all_probs = []
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for sequences, labels in test_loader:
            sequences = sequences.to(device)
            labels = labels.to(device)

            logits = model(sequences)
            if torch.isnan(logits).any() or torch.isinf(logits).any():
                print("Warning: NaN/Inf in logits during evaluation; zeroing batch")
                logits = torch.zeros_like(logits)

            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)

            all_probs.append(probs.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    all_probs = np.vstack(all_probs)
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # 🔹 Overall metrics (MACRO)
    acc = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='macro', zero_division=0
    )

    print("\n📊 TEST METRICS (Macro Average)")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-score : {f1:.4f}")

    # 🔹 Per-class metrics
    print("\n📌 Per-class Classification Report:")
    print(classification_report(
        all_labels,
        all_preds,
        target_names=['Normal', 'Shrew', 'SlowHTTP', 'SlowICMP'],
        zero_division=0
    ))

    # 🔹 Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(6,5))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=['Normal', 'Shrew', 'SlowHTTP', 'SlowICMP'],
        yticklabels=['Normal', 'Shrew', 'SlowHTTP', 'SlowICMP']
    )
    plt.title('Confusion Matrix (Test)')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.show()

    # 🔹 ROC & AUC (One-vs-Rest)
    from sklearn.preprocessing import label_binarize
    y_true_bin = label_binarize(all_labels, classes=list(range(num_classes)))

    plt.figure(figsize=(6,5))
    for c in range(num_classes):
        fpr, tpr, _ = roc_curve(y_true_bin[:, c], all_probs[:, c])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"Class {c} (AUC={roc_auc:.3f})")

    plt.plot([0,1], [0,1], 'k--')
    plt.title('ROC Curves (One-vs-Rest)')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.legend(loc='lower right')
    plt.show()

    return all_labels, all_preds

# ---------------- Main ----------------
def main():
    print("Device:", DEVICE)

    # ---------- LOAD & PREPROCESS ----------
    X_train, X_test, y_train, y_test, feature_cols, scaler = load_and_preprocess(DATA_PATH)

    print("\n✅ FEATURES USED FOR TRAINING:")
    for i, f in enumerate(feature_cols):
        print(f"{i+1:02d}. {f}")


    # ---------- DEBUG: SEQUENCE LABEL DISTRIBUTION ----------
    unique_seq, seq_counts = np.unique(
        np.concatenate([y_train, y_test]), return_counts=True
    )
    print("\n[DEBUG] Sequence Label Distribution:",
          {int(k): int(v) for k, v in zip(unique_seq, seq_counts)})

    # ---------- DATA LOADERS ----------
    train_dataset = SequenceDataset(X_train, y_train)
    test_dataset = SequenceDataset(X_test, y_test)

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE, shuffle=False
    )

    # ---------- MODEL ----------
    input_size = X_train.shape[2]
    num_classes = len(np.unique(np.concatenate([y_train, y_test])))

    print("Input features per time step:", input_size,
          "| Num classes:", num_classes)

    model = DESN_FEATUREATTENTION(
        input_size=input_size,
        reservoir_sizes=RESERVOIR_SIZES,
        num_classes=num_classes
    ).to(DEVICE)


    trainable_params = [p for p in model.parameters() if p.requires_grad]
    print("Trainable params:", sum(p.numel() for p in trainable_params))

    # ---------- CLASS-WEIGHTED LOSS (CRITICAL FIX) ----------
    class_counts = np.bincount(y_train)
    class_weights = 1.0 / class_counts
    class_weights = class_weights / class_weights.sum()
    class_weights = torch.tensor(
        class_weights, dtype=torch.float32
    ).to(DEVICE)

    print("Class counts:", class_counts)
    print("Class weights:", class_weights)

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.Adam(
        trainable_params, lr=LR, weight_decay=WEIGHT_DECAY
    )

    # ---------- DEBUG: FEATURE VARIANCE ----------
    feat_var = np.std(X_train, axis=(0, 1))
    print("\n[DEBUG] Feature variance:", feat_var)

    # ---------- TRAIN ----------
    train_model(
        model, train_loader, criterion, optimizer,
        DEVICE, num_epochs=NUM_EPOCHS
    )

    # ---------- EVALUATE ----------
    y_true, y_pred = evaluate_model(
        model, test_loader, DEVICE, num_classes=num_classes
    )

    # ---------- DEBUG: PREDICTION DISTRIBUTION ----------
    unique_preds, pred_counts = np.unique(y_pred, return_counts=True)
    print("\n[DEBUG] Model predicted:",
          {int(k): int(v) for k, v in zip(unique_preds, pred_counts)})

    # ---------- SAVE MODEL ----------
    torch.save({
        'model_state_dict': model.state_dict(),
        'feature_columns': feature_cols,
        'seq_len': SEQ_LEN,
        'reservoir_sizes': RESERVOIR_SIZES
    }, 'desn_fan_multiclass_23feat.pth')



    print("Saved checkpoint -> desn_fan_multiclass_23feat.pth")


if __name__ == "__main__":
    main()
