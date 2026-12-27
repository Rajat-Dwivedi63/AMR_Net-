# =============================================================================
# benchmark_multiseed.py
# The comparative benchmark (Random Forest vs MSDeepAMR adaptation vs AMRNet)
# repeated across random seeds.
#
# WHY THIS SCRIPT EXISTS
#   benchmark_sota_baselines.py trains each model once, with seed 42. Tables V
#   and VI of the manuscript, including the single Holm-significant result
#   (AMRNet vs random forest for S. aureus and oxacillin, adjusted p = 0.0358),
#   therefore rest on one draw from the training distribution.
#
#   The gate ablation run on 2026-12-26 showed why that matters: across five
#   seeds the AMRNet AUROC for S. aureus ranged from 0.8855 to 0.9080, while
#   Table V reports 0.9106 -- above every one of those five runs. The published
#   figure looks like a favourable draw rather than a typical one.
#
#   This script repeats the whole benchmark over several seeds and reports:
#     * mean +/- sample SD for every model, task and metric;
#     * the six paired DeLong tests, Holm-adjusted, computed separately FOR
#       EACH SEED, so it is visible whether a significant result is stable or
#       an artefact of one run;
#     * the same six tests on the median-AUROC seed, as the headline figure.
#
#   The decisive question it answers: does the S. aureus result survive?
#
# RELATIONSHIP TO benchmark_sota_baselines.py
#   That script is left untouched; it is the provenance of the published
#   tables. The model definitions, training loop, metric set, sampler,
#   drop_last rule and DeLong implementation here are copied from it verbatim,
#   so the two produce comparable numbers. Two assertions guard against drift:
#   the parameter counts must equal the published 25,165,377 (CNN) and
#   42,432,625 (AMRNet). If either architecture is edited in one file and not
#   the other, this script stops instead of silently reporting something else.
#
# PROTOCOL
#   Unchanged from the single-seed benchmark: 60 epochs, batch 32, Adam,
#   lr 1e-3, weight decay 1e-5, inverse-frequency sampling, early stopping on
#   validation AUROC with patience 15, best validation checkpoint restored,
#   threshold 0.5 for the thresholded metrics. Random forest: 100 trees,
#   balanced class weights. The test split is scored once per run.
#
# RUNTIME
#   3 tasks x N seeds x (1 forest + 2 networks). At the ~6 min per network
#   measured on this machine, five seeds is roughly 3 to 4 hours.
#
# USAGE
#   python -u benchmark_multiseed.py
#
#   Environment overrides:
#     AMRNET_SAVE_DIR          directory holding the *.npz splits
#     AMRNET_BENCH_DIR         output directory
#     AMRNET_BENCH_SEEDS       number of seeds, default 5 (42, 43, ...)
#     AMRNET_BENCH_EPOCHS      epoch limit, default 60
#     AMRNET_BENCH_BATCH       batch size, default 32
# =============================================================================

import os
import glob
import gc
import random

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    accuracy_score,
    precision_score,
    recall_score,
)
from scipy import stats

try:
    from google.colab import drive
    drive.mount('/content/drive')
except ImportError:
    pass


# =============================================================================
# 1. Configuration
# =============================================================================

BASE_SEED = 42
N_SEEDS = int(os.environ.get('AMRNET_BENCH_SEEDS', '5'))
SEEDS = [BASE_SEED + i for i in range(N_SEEDS)]

EPOCHS = int(os.environ.get('AMRNET_BENCH_EPOCHS', '60'))
BATCH_SIZE = int(os.environ.get('AMRNET_BENCH_BATCH', '32'))
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5
PATIENCE = 15
THRESHOLD = 0.5

# Published parameter counts; see the header note on drift.
EXPECTED_PARAMS = {'MSDeepAMR_Adapted': 25_165_377, 'AMRNet': 42_432_625}

REFERENCE_MODEL = 'AMRNet'
COMPARATORS = ['RandomForest', 'MSDeepAMR_Adapted']

PAIRS = [
    ('Escherichia_coli', 'Ciprofloxacin'),
    ('Klebsiella_pneumoniae', 'Ceftriaxone'),
    ('Staphylococcus_aureus', 'Oxacillin'),
]

# --- Path resolution --------------------------------------------------------
# Paths resolve relative to THIS FILE, not the shell's working directory, so
# `python <script>.py` works from any folder. For each directory the first
# candidate that actually contains the expected files wins. Environment
# variables still override everything (used by the Colab notebooks).
def _repo_root(start, markers=('requirements.txt', 'README.md', 'LICENSE'), levels=3):
    d = start
    for _ in range(levels + 1):
        if any(os.path.exists(os.path.join(d, m)) for m in markers):
            return d
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    return start


def _pick_dir(candidates, *required):
    """First candidate directory that exists and matches every glob pattern."""
    for cand in candidates:
        if cand and os.path.isdir(cand) and all(
                glob.glob(os.path.join(cand, pat)) for pat in required):
            return cand
    return None


HERE = os.path.dirname(os.path.abspath(__file__))
REPO = _repo_root(HERE)
IN_COLAB = os.path.exists('/content/drive/MyDrive')
ROOT = os.environ.get('AMRNET_ROOT', '/content/drive/MyDrive/TL-MALDI-AMR')   # project folder on Drive

_PROCESSED = [os.path.join(REPO, 'processed'),
              os.path.join(REPO, 'amrnet_data', 'processed'),
              os.path.join(REPO, 'processed_v2'),
              os.path.join(ROOT, 'processed_v2') if IN_COLAB else None,
              os.path.join(ROOT, 'processed') if IN_COLAB else None]
_PROCESSED_FALLBACK = (os.path.join(ROOT, 'processed_v2') if IN_COLAB
                       else os.path.join(REPO, 'processed'))

DATA_DIR = (os.environ.get('AMRNET_SAVE_DIR')
            or _pick_dir(_PROCESSED, '*.npz')
            or _PROCESSED_FALLBACK)

# A new subfolder, so nothing from the single-seed benchmark is overwritten.
OUTPUT_DIR = os.environ.get('AMRNET_BENCH_DIR') or os.path.join(
    ROOT if IN_COLAB else REPO, 'benchmark_results_v3', 'multiseed')
os.makedirs(OUTPUT_DIR, exist_ok=True)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =============================================================================
# 2. Dataset and sampler (copied from benchmark_sota_baselines.py)
# =============================================================================

class SpectraDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def get_weighted_sampler(y):
    y = np.asarray(y).astype(int)
    class_counts = np.bincount(y, minlength=2)
    class_weights = 1.0 / np.maximum(class_counts, 1)
    sample_weights = class_weights[y]
    return WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.double),
        num_samples=len(sample_weights),
        replacement=True,
    )


# =============================================================================
# 3. Models (copied verbatim; parameter counts asserted below)
# =============================================================================

class MSDeepAMR(nn.Module):
    """MSDeepAMR adaptation. Reference: Lopez-Cortes et al. (2024),
    DOI 10.3389/fmicb.2024.1361795."""

    def __init__(self, input_dim=6000):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=17, padding=8),
            nn.BatchNorm1d(64), nn.ReLU(), nn.AvgPool1d(2))
        self.conv2 = nn.Sequential(
            nn.Conv1d(64, 128, kernel_size=9, padding=4),
            nn.BatchNorm1d(128), nn.ReLU(), nn.AvgPool1d(2))
        self.conv3 = nn.Sequential(
            nn.Conv1d(128, 256, kernel_size=5, padding=2),
            nn.BatchNorm1d(256), nn.ReLU(), nn.AvgPool1d(2))
        self.conv4 = nn.Sequential(
            nn.Conv1d(256, 256, kernel_size=5, padding=2),
            nn.BatchNorm1d(256), nn.ReLU(), nn.AvgPool1d(2))

        final_length = input_dim // 16     # four pooling layers
        self.flatten = nn.Flatten()
        self.classifier = nn.Sequential(
            nn.Dropout(0.65),
            nn.Linear(256 * final_length, 256), nn.ReLU(),
            nn.Linear(256, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, 1))

    def forward(self, x):
        x = x.unsqueeze(1)                 # [B, 6000] -> [B, 1, 6000]
        x = self.conv4(self.conv3(self.conv2(self.conv1(x))))
        return self.classifier(self.flatten(x)).squeeze(-1)


class AMRNet(nn.Module):
    """AMRNet, with the multiplicative input gate."""

    def __init__(self, input_dim=6000, hidden_dims=(1024, 256, 64), dropout=0.3):
        super().__init__()
        self.attention = nn.Sequential(nn.Linear(input_dim, input_dim), nn.Sigmoid())

        layers, previous_dim = [], input_dim
        for hidden_dim in hidden_dims:
            layers.extend([nn.Linear(previous_dim, hidden_dim),
                           nn.BatchNorm1d(hidden_dim),
                           nn.ReLU(),
                           nn.Dropout(dropout)])
            previous_dim = hidden_dim
        self.backbone = nn.Sequential(*layers)
        self.classifier = nn.Linear(previous_dim, 1)

    def forward(self, x, return_attention=False):
        attention_weights = self.attention(x)
        features = self.backbone(x * attention_weights)
        logits = self.classifier(features).squeeze(-1)
        if return_attention:
            return logits, attention_weights
        return logits


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# =============================================================================
# 4. Training and prediction (copied from benchmark_sota_baselines.py)
# =============================================================================

def predict_proba_nn(model, X, batch_size=64):
    model.eval()
    loader = DataLoader(SpectraDataset(X, np.zeros(len(X))),
                        batch_size=batch_size, shuffle=False)
    probabilities = []
    with torch.no_grad():
        for xb, _ in loader:
            probs = torch.sigmoid(model(xb.to(DEVICE)))
            probabilities.append(probs.cpu().numpy().reshape(-1))
    return np.concatenate(probabilities)


def train_neural_model(model, X_train, y_train, X_val, y_val, label):
    train_dataset = SpectraDataset(X_train, y_train)
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=get_weighted_sampler(y_train),
        drop_last=(len(train_dataset) % BATCH_SIZE == 1),   # as in the original
    )

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE,
                                 weight_decay=WEIGHT_DECAY)

    best_auroc, best_state, best_epoch = -np.inf, None, 0
    no_improvement, last_epoch = 0, 0

    for epoch in range(EPOCHS):
        last_epoch = epoch + 1
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        val_auroc = roc_auc_score(y_val, predict_proba_nn(model, X_val))

        if val_auroc > best_auroc:
            best_auroc, best_epoch, no_improvement = val_auroc, epoch + 1, 0
            # Clone, or the "best" snapshot follows the live weights.
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        else:
            no_improvement += 1
            if no_improvement >= PATIENCE:
                break

    if best_state is None:
        raise RuntimeError(f"No checkpoint recorded for {label}.")
    model.load_state_dict(best_state)
    return model, best_auroc, best_epoch, last_epoch


def calculate_metrics(y_true, probabilities):
    predictions = (probabilities >= THRESHOLD).astype(int)
    return {
        'AUROC': roc_auc_score(y_true, probabilities),
        'Average_Precision': average_precision_score(y_true, probabilities),
        'F1': f1_score(y_true, predictions, zero_division=0),
        'Accuracy': accuracy_score(y_true, predictions),
        'Precision': precision_score(y_true, predictions, zero_division=0),
        'Recall': recall_score(y_true, predictions, zero_division=0),
    }


def validate_dataset(X, y, split_name):
    if X.ndim != 2 or X.shape[1] != 6000:
        raise ValueError(f"{split_name}: expected 6000 features, received {X.shape}")
    if len(X) != len(y):
        raise ValueError(f"{split_name}: X and y length mismatch.")
    if not np.isfinite(X).all():
        raise ValueError(f"{split_name}: NaN or Inf detected.")
    if set(np.unique(y)) != {0, 1}:
        raise ValueError(f"{split_name}: invalid or missing classes.")


# =============================================================================
# 5. Paired DeLong test and Holm adjustment
# =============================================================================

def delong_roc_variance(ground_truth, predictions):
    ground_truth = np.asarray(ground_truth)
    predictions = [np.asarray(p) for p in predictions]
    k = len(predictions)

    positive_mask = ground_truth == 1
    negative_mask = ground_truth == 0
    m, n = int(positive_mask.sum()), int(negative_mask.sum())
    if m < 2 or n < 2:
        raise ValueError("DeLong test requires at least two observations of each class.")

    v10 = np.empty((m, k))
    v01 = np.empty((n, k))
    aucs = np.empty(k)

    for r in range(k):
        pos = predictions[r][positive_mask]
        neg = predictions[r][negative_mask]
        difference = pos[:, None] - neg[None, :]
        psi = np.where(difference > 0, 1.0, np.where(difference == 0, 0.5, 0.0))
        v10[:, r] = np.mean(psi, axis=1)
        v01[:, r] = np.mean(psi, axis=0)
        aucs[r] = np.mean(v10[:, r])

    s10 = np.atleast_2d(np.cov(v10, rowvar=False))
    s01 = np.atleast_2d(np.cov(v01, rowvar=False))
    return aucs, s10 / m + s01 / n


def paired_delong_test(ground_truth, pred_a, pred_b):
    aucs, covariance = delong_roc_variance(ground_truth, [pred_a, pred_b])
    difference = aucs[0] - aucs[1]
    variance_difference = (covariance[0, 0] + covariance[1, 1]
                           - 2.0 * covariance[0, 1])
    if variance_difference <= 0:
        return np.nan, np.nan
    z_score = difference / np.sqrt(variance_difference)
    return z_score, 2.0 * stats.norm.sf(abs(z_score))


def holm_adjust(p_values):
    """Holm step-down adjustment, matching the manuscript's manual procedure.

    For ordered raw values p_(1) <= ... <= p_(n), the adjusted value at rank i
    is the largest of (n - j + 1) * p_(j) for j <= i, capped at one.
    """
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * (n - np.arange(n))
    adj_sorted = np.minimum(np.maximum.accumulate(ranked), 1.0)
    adj = np.empty(n)
    adj[order] = adj_sorted
    return adj


# =============================================================================
# 6. Run the benchmark
# =============================================================================

def main():
    print("=" * 78)
    print("AMRNet comparative benchmark, repeated across seeds")
    print("=" * 78)
    print(f"Device         : {DEVICE}"
          + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))
    print(f"Splits read    : {DATA_DIR}")
    print(f"Results written: {OUTPUT_DIR}")
    print(f"Seeds          : {SEEDS}")
    print(f"Protocol       : {EPOCHS} epochs max, batch {BATCH_SIZE}, patience {PATIENCE}")
    print(f"Total runs     : {len(PAIRS)} tasks x {len(SEEDS)} seeds x 3 models "
          f"= {len(PAIRS) * len(SEEDS) * 3}")
    if DEVICE.type == 'cpu':
        print("NOTE: no CUDA device found. Expect this to be slow; reduce the seed "
              "count with AMRNET_BENCH_SEEDS for a first look.")
    print()

    # Guard against the architectures drifting apart from the original script.
    for name, cls in (('MSDeepAMR_Adapted', MSDeepAMR), ('AMRNet', AMRNet)):
        probe = count_parameters(cls(input_dim=6000))
        expected = EXPECTED_PARAMS[name]
        status = 'matches the published count' if probe == expected else 'MISMATCH'
        print(f"  {name:<19s} {probe:>12,} parameters   {status}")
        if probe != expected:
            raise SystemExit(
                f"\n{name} has {probe:,} trainable parameters but the manuscript "
                f"reports {expected:,}. The architecture here and in "
                f"benchmark_sota_baselines.py have diverged; reconcile them before "
                f"running, or these results will not be comparable with Table V.")
    print()

    per_seed_rows = []
    delong_rows = []

    for species, antibiotic in PAIRS:
        tag = f"{species}_{antibiotic}"
        npz_path = os.path.join(DATA_DIR, f"{tag}.npz")
        if not os.path.exists(npz_path):
            print(f"Skipping {tag}: {npz_path} not found. "
                  f"Run train_amrnet_driams_a.py first.")
            continue

        with np.load(npz_path) as data:
            X_train = data['X_train'].astype(np.float32)
            X_val = data['X_val'].astype(np.float32)
            X_test = data['X_test'].astype(np.float32)
            y_train = data['y_train'].reshape(-1)
            y_val = data['y_val'].reshape(-1)
            y_test = data['y_test'].reshape(-1)

        validate_dataset(X_train, y_train, "Train")
        validate_dataset(X_val, y_val, "Validation")
        validate_dataset(X_test, y_test, "Test")

        print("=" * 78)
        print(f"{species.replace('_', ' ')} / {antibiotic}")
        print(f"  train {len(y_train)} | val {len(y_val)} | test {len(y_test)} "
              f"(test resistant {int(y_test.sum())}, "
              f"susceptible {int((y_test == 0).sum())})")
        print("=" * 78)

        probs_by_seed = {}

        for seed in SEEDS:
            probs = {}

            # ---- Random forest ------------------------------------------
            set_seed(seed)
            rf = RandomForestClassifier(n_estimators=100, class_weight='balanced',
                                        random_state=seed, n_jobs=-1)
            rf.fit(X_train, y_train)
            probs['RandomForest'] = rf.predict_proba(X_test)[:, 1]
            m = calculate_metrics(y_test, probs['RandomForest'])
            per_seed_rows.append({
                'Species': species.replace('_', ' '), 'Antibiotic': antibiotic,
                'Model': 'RandomForest', 'Seed': seed, 'Parameters': np.nan,
                'Best_epoch': np.nan, 'Last_epoch': np.nan,
                'Best_val_AUROC': np.nan, **m})
            print(f"  seed {seed} | {'RandomForest':<19s} | "
                  f"test AUROC {m['AUROC']:.4f} | AP {m['Average_Precision']:.4f} "
                  f"| F1 {m['F1']:.4f} | rec {m['Recall']:.4f}")
            del rf
            gc.collect()

            # ---- Neural models ------------------------------------------
            for name, cls in (('MSDeepAMR_Adapted', MSDeepAMR), ('AMRNet', AMRNet)):
                set_seed(seed)
                model = cls(input_dim=X_train.shape[1]).to(DEVICE)
                model, best_val, best_epoch, last_epoch = train_neural_model(
                    model, X_train, y_train, X_val, y_val, f"{name} seed {seed}")
                probs[name] = predict_proba_nn(model, X_test)

                m = calculate_metrics(y_test, probs[name])
                per_seed_rows.append({
                    'Species': species.replace('_', ' '), 'Antibiotic': antibiotic,
                    'Model': name, 'Seed': seed,
                    'Parameters': count_parameters(model),
                    'Best_epoch': best_epoch, 'Last_epoch': last_epoch,
                    'Best_val_AUROC': best_val, **m})
                print(f"  seed {seed} | {name:<19s} | val {best_val:.4f} "
                      f"(ep {best_epoch:>2d}) | test AUROC {m['AUROC']:.4f} "
                      f"| AP {m['Average_Precision']:.4f} | F1 {m['F1']:.4f} "
                      f"| rec {m['Recall']:.4f}")

                del model
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            probs_by_seed[seed] = probs

            pd.DataFrame({
                'Test_Index': np.arange(len(y_test)),
                'True_Label': y_test,
                'RF_Probability': probs['RandomForest'],
                'MSDeepAMR_Probability': probs['MSDeepAMR_Adapted'],
                'AMRNet_Probability': probs['AMRNet'],
            }).to_csv(os.path.join(OUTPUT_DIR, f'{tag}_predictions_seed{seed}.csv'),
                      index=False)

            # ---- Paired DeLong for THIS seed -----------------------------
            for comparator in COMPARATORS:
                z, p = paired_delong_test(y_test, probs[REFERENCE_MODEL],
                                          probs[comparator])
                delong_rows.append({
                    'Species': species.replace('_', ' '), 'Antibiotic': antibiotic,
                    'Seed': seed, 'Reference': REFERENCE_MODEL,
                    'Comparator': comparator,
                    'AUROC_reference': roc_auc_score(y_test, probs[REFERENCE_MODEL]),
                    'AUROC_comparator': roc_auc_score(y_test, probs[comparator]),
                    'Delta_AUROC': (roc_auc_score(y_test, probs[REFERENCE_MODEL])
                                    - roc_auc_score(y_test, probs[comparator])),
                    'z': z, 'Raw_p': p})

            print()

        del X_train, X_val, X_test, y_train, y_val, y_test, probs_by_seed
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not per_seed_rows:
        print("\nNo tasks were run. Nothing written.")
        return

    # ---- Per-seed metrics ---------------------------------------------------
    per_seed = pd.DataFrame(per_seed_rows)
    per_seed.to_csv(os.path.join(OUTPUT_DIR, 'benchmark_multiseed_per_seed.csv'),
                    index=False)

    # ---- Mean +/- SD --------------------------------------------------------
    metric_cols = ['AUROC', 'Average_Precision', 'F1', 'Accuracy',
                   'Precision', 'Recall']
    grouped = per_seed.groupby(['Species', 'Antibiotic', 'Model'], sort=False)
    summary = grouped[metric_cols].agg(['mean', 'std'])
    summary.columns = [f'{metric}_{stat}' for metric, stat in summary.columns]
    summary = summary.reset_index()
    summary['N_seeds'] = grouped.size().values
    for metric in metric_cols:
        summary[f'{metric}_report'] = (
            summary[f'{metric}_mean'].map('{:.4f}'.format) + ' ± '
            + summary[f'{metric}_std'].map('{:.4f}'.format))
    summary.to_csv(os.path.join(OUTPUT_DIR, 'benchmark_multiseed_summary.csv'),
                   index=False)

    # ---- Holm WITHIN each seed (family of six, as in the manuscript) --------
    delong = pd.DataFrame(delong_rows)
    delong['Holm_p'] = np.nan
    for seed, idx in delong.groupby('Seed', sort=False).groups.items():
        delong.loc[idx, 'Holm_p'] = holm_adjust(delong.loc[idx, 'Raw_p'].values)
    delong['Significant_0.05'] = delong['Holm_p'] < 0.05
    delong = delong.sort_values(['Species', 'Comparator', 'Seed'])
    delong.to_csv(os.path.join(OUTPUT_DIR, 'benchmark_multiseed_delong_per_seed.csv'),
                  index=False)

    # ---- Headline: the median-AUROC seed per task --------------------------
    headline = []
    for (species, antibiotic), sub in per_seed[
            per_seed.Model == REFERENCE_MODEL].groupby(
            ['Species', 'Antibiotic'], sort=False):
        ordered = sub.sort_values('AUROC')['Seed'].tolist()
        median_seed = ordered[len(ordered) // 2]
        hit = delong[(delong.Species == species)
                     & (delong.Antibiotic == antibiotic)
                     & (delong.Seed == median_seed)]
        headline.append(hit)
    headline = pd.concat(headline, ignore_index=True)
    headline['Holm_p'] = holm_adjust(headline['Raw_p'].values)
    headline['Significant_0.05'] = headline['Holm_p'] < 0.05
    headline.to_csv(
        os.path.join(OUTPUT_DIR, 'benchmark_multiseed_delong_median.csv'), index=False)

    # ---- Console summary ---------------------------------------------------
    print("\n" + "=" * 78)
    print(f"MEAN +/- SAMPLE SD ACROSS {len(SEEDS)} SEEDS  (replaces Table V)")
    print("=" * 78)
    print(summary[['Species', 'Antibiotic', 'Model', 'AUROC_report',
                   'Average_Precision_report', 'F1_report', 'Recall_report']]
          .to_string(index=False))

    print("\n" + "=" * 78)
    print("DOES ANY RESULT SURVIVE? Holm-adjusted significance, seed by seed")
    print("=" * 78)
    stability = (delong.groupby(['Species', 'Antibiotic', 'Comparator'], sort=False)
                 .agg(Seeds=('Seed', 'size'),
                      Significant_seeds=('Significant_0.05', 'sum'),
                      Mean_delta=('Delta_AUROC', 'mean'),
                      Min_raw_p=('Raw_p', 'min'),
                      Max_raw_p=('Raw_p', 'max'))
                 .reset_index())
    print(stability.to_string(index=False))

    print("\n" + "=" * 78)
    print("HEADLINE TESTS, MEDIAN-AUROC SEED PER TASK  (replaces Table VI)")
    print("=" * 78)
    print(headline[['Species', 'Antibiotic', 'Comparator', 'Seed', 'Delta_AUROC',
                    'z', 'Raw_p', 'Holm_p', 'Significant_0.05']]
          .to_string(index=False))

    print("\n" + "=" * 78)
    print("HOW TO READ THIS")
    print("=" * 78)
    print(
        "  'Significant_seeds' is the number of seeds, out of those run, in which\n"
        "  that comparison survived Holm adjustment. Read it as follows:\n"
        "\n"
        "    all seeds   : the finding is stable and can be reported as such.\n"
        "    some seeds  : the published single-seed result was a favourable draw.\n"
        "                  Report mean +/- SD and say how many seeds reached\n"
        "                  significance. Do not report the best one alone.\n"
        "    no seeds    : the published result does not replicate. Table VI\n"
        "                  needs revising.\n"
        "\n"
        "  Holm is applied within each seed, across that seed's six tests, which\n"
        "  is the family the manuscript corrects over. The median-seed table uses\n"
        "  the same six tests on one representative run, chosen as the median so\n"
        "  it is neither the best nor the worst draw.\n"
        "\n"
        "  A nonsignificant result does not establish equivalence; with these test\n"
        "  sizes only fairly large differences are detectable."
    )
    print()
    print("Files written:")
    for name in ('benchmark_multiseed_per_seed.csv',
                 'benchmark_multiseed_summary.csv',
                 'benchmark_multiseed_delong_per_seed.csv',
                 'benchmark_multiseed_delong_median.csv'):
        print(f"  {os.path.join(OUTPUT_DIR, name)}")
    print(f"  {os.path.join(OUTPUT_DIR, '<task>_predictions_seed<seed>.csv')}  (per record)")


if __name__ == '__main__':
    main()
