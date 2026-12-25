# =============================================================================
# five_fold_cross_validation.py (corrected)
# Evaluates AMRNet using 5-fold Stratified Cross-Validation on DRIAMS-A.
#
# Key Features:
#   1. StratifiedKFold (n_splits=5) preserves resistant/susceptible class ratios.
#   2. Leak-free scaling: StandardScaler is fitted on the training portion only.
#   3. Dynamic batch rebalancing: WeightedRandomSampler on training splits.
#   4. Early stopping (patience=15) on an INNER validation split carved out of
#      each training fold, so the held-out fold is never used for model
#      selection and the reported metrics are unbiased.
#   5. Exports mean ± std (AUROC, AUPRC, F1, Accuracy) for manuscript tables.
#
# Fixes vs. the previous version:
#   1. best_state is now a CLONED copy (before, state_dict() returned live
#      references, so the last epoch was restored instead of the best one).
#   2. Checkpoint selection used the same fold that was reported; it now uses
#      an inner split, and the held-out fold is scored once.
#   3. drop_last=True on the training loader (BatchNorm crashes on a final
#      batch of size 1).
#   4. Seeds are set per fold, so each fold is reproducible on its own.
#   5. Paths work outside Colab (override with AMRNET_SAVE_DIR).
# =============================================================================

import os
import gc
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    accuracy_score
)

# Mount Google Drive if in Google Colab
try:
    from google.colab import drive
    drive.mount('/content/drive')
except ImportError:
    pass

# --- Configuration ---
SEED = 42
INNER_VAL_FRACTION = 0.15   # share of each training fold used for early stopping


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(SEED)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Executing on device: {DEVICE}")

ROOT = os.environ.get('AMRNET_ROOT', '/content/drive/MyDrive/TL-MALDI-AMR')   # project folder on Drive
if os.path.exists('/content/drive/MyDrive'):
    DATA_DIR = os.environ.get('AMRNET_SAVE_DIR', os.path.join(ROOT, 'processed_v2'))
else:
    DATA_DIR = os.environ.get('AMRNET_SAVE_DIR', './amrnet_data/processed')
OUTPUT_CSV = os.path.join(DATA_DIR, 'five_fold_cv_results.csv')

SPECIES_ANTIBIOTICS = [
    ('Escherichia coli', 'Ciprofloxacin'),
    ('Klebsiella pneumoniae', 'Ceftriaxone'),
    ('Staphylococcus aureus', 'Oxacillin')
]


# %% Step 1 — Dataset Class & Sampler
class SpectraDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def get_weighted_sampler(y_train):
    """Calculates inverse class frequencies to rebalance imbalanced batches."""
    y_int = np.asarray(y_train).astype(int)
    class_counts = np.bincount(y_int)
    class_weights = 1.0 / np.maximum(class_counts, 1)
    sample_weights = class_weights[y_int]
    return WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.float),
        num_samples=len(sample_weights),
        replacement=True
    )


# %% Step 2 — AMRNet Architecture
class AMRNet(nn.Module):
    def __init__(self, input_dim=6000, hidden_dims=(1024, 256, 64), dropout=0.3):
        super().__init__()
        # Input-level gate. NOTE: a dense, input-dependent Linear(6000, 6000)
        # followed by a sigmoid, not a single per-bin weight vector.
        self.attention = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.Sigmoid()
        )
        # Deep representation backbone
        layers = []
        prev_dim = input_dim
        for h in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h),
                nn.BatchNorm1d(h),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = h

        self.backbone = nn.Sequential(*layers)
        self.classifier = nn.Linear(prev_dim, 1)

    def forward(self, x, return_attention=False):
        attn_weights = self.attention(x)
        features = self.backbone(x * attn_weights)
        logits = self.classifier(features).squeeze(-1)
        if return_attention:
            return logits, attn_weights
        return logits


# %% Step 3 — Single Fold Training & Evaluation
def predict_probs(model, X, batch_size=64):
    model.eval()
    loader = DataLoader(SpectraDataset(X, np.zeros(len(X))), batch_size=batch_size, shuffle=False)
    probs = []
    with torch.no_grad():
        for xb, _ in loader:
            probs.append(torch.sigmoid(model(xb.to(DEVICE))).cpu().numpy().flatten())
    return np.concatenate(probs)


def train_and_eval_fold(X_train, y_train, X_test, y_test, fold_seed,
                        epochs=60, batch_size=64, lr=1e-3, patience=15):
    set_seed(fold_seed)

    # Inner split: early stopping uses X_inner_val; X_test (the held-out fold)
    # is touched only once, at the very end.
    X_fit, X_inner, y_fit, y_inner = train_test_split(
        X_train, y_train, test_size=INNER_VAL_FRACTION,
        stratify=y_train, random_state=fold_seed
    )

    # Leak-free scaling: fit strictly on the fitting portion.
    scaler = StandardScaler()
    X_fit = scaler.fit_transform(X_fit).astype(np.float32)
    X_inner = scaler.transform(X_inner).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)

    train_loader = DataLoader(
        SpectraDataset(X_fit, y_fit),
        batch_size=batch_size,
        sampler=get_weighted_sampler(y_fit),
        drop_last=True            # avoid BatchNorm error on a final batch of 1
    )

    model = AMRNet(input_dim=X_fit.shape[1]).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    criterion = nn.BCEWithLogitsLoss()

    best_auroc = -1.0
    best_state = None
    no_improve = 0

    for epoch in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        inner_auroc = roc_auc_score(y_inner, predict_probs(model, X_inner))

        if inner_auroc > best_auroc:
            best_auroc = inner_auroc
            # FIX: clone -- state_dict() alone returns live references that the
            # optimizer keeps modifying, so "best" would be overwritten.
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    # Restore best checkpoint (by inner-validation AUROC)
    if best_state is not None:
        model.load_state_dict(best_state)

    # Single evaluation on the held-out fold
    test_probs = predict_probs(model, X_test)
    # NOTE: the weighted sampler trains on a balanced prior, so the 0.5
    # threshold over-predicts resistance; AUROC/AUPRC are threshold-free.
    test_pred = (test_probs >= 0.5).astype(int)

    metrics = {
        'auroc': roc_auc_score(y_test, test_probs),
        'auprc': average_precision_score(y_test, test_probs),
        'f1': f1_score(y_test, test_pred, zero_division=0),
        'acc': accuracy_score(y_test, test_pred),
        'inner_val_auroc': best_auroc,
    }

    del model, optimizer, train_loader
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return metrics


# %% Step 4 — 5-Fold Cross-Validation Execution
summary_rows = []

for species, antibiotic in SPECIES_ANTIBIOTICS:
    tag = f"{species.replace(' ', '_')}_{antibiotic}"
    npz_path = os.path.join(DATA_DIR, f"{tag}.npz")

    if not os.path.exists(npz_path):
        print(f"Skipping {tag}: {npz_path} not found.")
        continue

    print(f"\n{'='*70}")
    print(f"Starting 5-Fold Cross-Validation: {species} / {antibiotic}")
    print(f"{'='*70}")

    data = np.load(npz_path)
    # Reassemble complete dataset to form clean cross-validation folds.
    # (The stored arrays were standardised with train-split statistics; each
    # fold re-fits its own scaler below, which is an affine no-op on top.)
    X = np.concatenate([data['X_train'], data['X_val'], data['X_test']], axis=0)
    y = np.concatenate([data['y_train'], data['y_val'], data['y_test']], axis=0)

    print(f"Total samples: {len(y)} (Resistant: {int(y.sum())}, Susceptible: {int((y == 0).sum())})")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    fold_metrics = []

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_te, y_te = X[test_idx], y[test_idx]

        metrics = train_and_eval_fold(X_tr, y_tr, X_te, y_te, fold_seed=SEED + fold)
        fold_metrics.append(metrics)

        print(f"  Fold {fold + 1}/5 | "
              f"AUROC: {metrics['auroc']:.4f} | "
              f"AUPRC: {metrics['auprc']:.4f} | "
              f"F1: {metrics['f1']:.4f} | "
              f"Acc: {metrics['acc']:.4f} | "
              f"(inner-val AUROC: {metrics['inner_val_auroc']:.4f})")

    # Compute fold statistics (mean ± std)
    df_folds = pd.DataFrame(fold_metrics)
    mean_scores = df_folds.mean()
    std_scores = df_folds.std()

    print(f"\n--- {species} / {antibiotic} Aggregate (Mean ± Std) ---")
    print(f"AUROC:    {mean_scores['auroc']:.4f} ± {std_scores['auroc']:.4f}")
    print(f"AUPRC:    {mean_scores['auprc']:.4f} ± {std_scores['auprc']:.4f}")
    print(f"F1-Score: {mean_scores['f1']:.4f} ± {std_scores['f1']:.4f}")
    print(f"Accuracy: {mean_scores['acc']:.4f} ± {std_scores['acc']:.4f}")

    summary_rows.append({
        'Species': species,
        'Antibiotic': antibiotic,
        'AUROC': f"{mean_scores['auroc']:.3f} ± {std_scores['auroc']:.3f}",
        'AUPRC': f"{mean_scores['auprc']:.3f} ± {std_scores['auprc']:.3f}",
        'F1': f"{mean_scores['f1']:.3f} ± {std_scores['f1']:.3f}",
        'Accuracy': f"{mean_scores['acc']:.3f} ± {std_scores['acc']:.3f}",
        'Raw_AUROC_Mean': mean_scores['auroc'],
        'Raw_AUROC_Std': std_scores['auroc'],
    })

# %% Step 5 — Save Summary Results Table
if summary_rows:
    results_df = pd.DataFrame(summary_rows)
    os.makedirs(DATA_DIR, exist_ok=True)
    results_df.to_csv(OUTPUT_CSV, index=False)
    print(f"\n{'='*70}")
    print("5-Fold Cross-Validation completed successfully.")
    print(f"Results table saved to: {OUTPUT_CSV}")
    print(f"{'='*70}\n")
    print(results_df[['Species', 'Antibiotic', 'AUROC', 'AUPRC', 'F1', 'Accuracy']].to_string(index=False))
