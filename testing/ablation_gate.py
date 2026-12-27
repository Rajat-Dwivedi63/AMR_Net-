# =============================================================================
# ablation_gate.py
# Controlled ablation of the AMRNet input gate, repeated across random seeds.
#
# WHY THIS SCRIPT EXISTS
#   AMRNet's gate is nn.Linear(6000, 6000) followed by a sigmoid, applied
#   multiplicatively:
#
#       h = x * sigma(W x + b)
#
#   That block holds 36,006,000 of the model's 42,432,625 trainable parameters
#   (84.9%). Nothing in the main pipeline isolates its contribution, so neither
#   the accuracy results nor the gate-based saliency analysis can currently be
#   attributed to gating rather than to capacity.
#
#   This script trains three arms on identical splits with identical training
#   settings, so the comparison is controlled:
#
#     A  gated       x * sigmoid(Wx + b) -> backbone      42,432,625 params
#     B  nogate      backbone(x)                           6,426,625 params
#     C  densematch  ReLU(BN(Wx + b))    -> backbone      42,444,625 params
#
#   A vs B removes the gate block entirely, together with its capacity.
#   A vs C holds capacity fixed (within 0.03%) and changes only the mechanism:
#   multiplicative gating against an ordinary additive dense layer.
#
#   Arm C is the comparison a reviewer will ask for. Without it, any A-vs-B
#   difference is confounded with a 36-million-parameter difference.
#
# WHAT IT REPORTS
#   * Per-seed AUROC / average precision / F1 / accuracy for every arm and task.
#   * Mean +/- sample standard deviation across seeds.
#   * Paired two-sided DeLong tests (A vs B, A vs C) on the same held-out
#     records, with Holm adjustment across the whole family of tests.
#   * Per-record predicted probabilities, so DeLong and Holm can be recomputed
#     without retraining.
#
# WHAT IT DOES NOT DO
#   * It writes no model checkpoints (3 arms x 3 tasks x 5 seeds would be tens
#     of gigabytes) and overwrites no existing file: all output goes to a new
#     'ablation' subdirectory of the save directory.
#   * A nonsignificant result does not establish equivalence.
#
# PROTOCOL
#   Training settings follow the comparative benchmark (Table II, row 2):
#   60 epochs, batch 32, Adam, lr 1e-3, weight decay 1e-5, inverse-frequency
#   sampling, early stopping on validation AUROC with patience 15, best
#   validation checkpoint restored. The held-out test split is scored once per
#   run. Thresholded metrics use 0.5 and are reported for continuity with the
#   existing tables; the sampler trains on a balanced prior, so AUROC and
#   average precision are the threshold-free summaries.
#
# USAGE
#   python ablation_gate.py
#
#   Environment overrides:
#     AMRNET_SAVE_DIR         directory holding the *.npz splits
#     AMRNET_ABLATION_SEEDS   number of seeds, default 5 (seeds 42, 43, ...)
#     AMRNET_ABLATION_EPOCHS  epoch limit, default 60
#     AMRNET_ABLATION_BATCH   batch size, default 32
# =============================================================================

import os
import glob
import gc
import random
import itertools

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    accuracy_score,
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
N_SEEDS = int(os.environ.get('AMRNET_ABLATION_SEEDS', '5'))
SEEDS = [BASE_SEED + i for i in range(N_SEEDS)]

EPOCHS = int(os.environ.get('AMRNET_ABLATION_EPOCHS', '60'))
BATCH_SIZE = int(os.environ.get('AMRNET_ABLATION_BATCH', '32'))
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5
PATIENCE = 15
THRESHOLD = 0.5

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

OUTPUT_DIR = os.path.join(DATA_DIR, 'ablation')
os.makedirs(OUTPUT_DIR, exist_ok=True)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

PAIRS = [
    ('Escherichia_coli', 'Ciprofloxacin'),
    ('Klebsiella_pneumoniae', 'Ceftriaxone'),
    ('Staphylococcus_aureus', 'Oxacillin'),
]

# Arm A is the reference in every paired test.
ARMS = ['gated', 'nogate', 'densematch']
REFERENCE_ARM = 'gated'
COMPARATORS = ['nogate', 'densematch']


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# =============================================================================
# 2. Dataset and sampler (identical to the main pipeline)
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
    """Inverse class-frequency sampling, as used throughout the pipeline."""
    y_int = np.asarray(y).astype(int)
    class_counts = np.bincount(y_int, minlength=2)
    class_weights = 1.0 / np.maximum(class_counts, 1)
    sample_weights = class_weights[y_int]
    return WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.double),
        num_samples=len(sample_weights),
        replacement=True,
    )


# =============================================================================
# 3. The three arms
#
# The backbone, dropout, batch normalization, classifier head and training
# schedule are identical in all three. Only the input block differs.
# =============================================================================

def _make_backbone(input_dim, hidden_dims, dropout):
    layers, prev_dim = [], input_dim
    for h in hidden_dims:
        layers += [nn.Linear(prev_dim, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
        prev_dim = h
    return nn.Sequential(*layers), prev_dim


class AblationNet(nn.Module):
    """One architecture with three selectable input blocks.

    arm='gated'       h = x * sigmoid(Wx + b)        the published AMRNet
    arm='nogate'      h = x                           gate block removed
    arm='densematch'  h = ReLU(BatchNorm(Wx + b))     same capacity, additive
    """

    def __init__(self, arm, input_dim=6000, hidden_dims=(1024, 256, 64), dropout=0.3):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f"Unknown arm '{arm}'; expected one of {ARMS}.")
        self.arm = arm

        if arm == 'gated':
            self.gate = nn.Sequential(nn.Linear(input_dim, input_dim), nn.Sigmoid())
        elif arm == 'densematch':
            self.pre = nn.Sequential(
                nn.Linear(input_dim, input_dim),
                nn.BatchNorm1d(input_dim),
                nn.ReLU(),
            )

        self.backbone, prev_dim = _make_backbone(input_dim, hidden_dims, dropout)
        self.classifier = nn.Linear(prev_dim, 1)

    def forward(self, x):
        if self.arm == 'gated':
            x = x * self.gate(x)
        elif self.arm == 'densematch':
            x = self.pre(x)
        return self.classifier(self.backbone(x)).squeeze(-1)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# =============================================================================
# 4. Training and prediction
# =============================================================================

def predict_proba(model, X, batch_size=64):
    model.eval()
    loader = DataLoader(SpectraDataset(X, np.zeros(len(X))), batch_size=batch_size, shuffle=False)
    out = []
    with torch.no_grad():
        for xb, _ in loader:
            out.append(torch.sigmoid(model(xb.to(DEVICE))).cpu().numpy().reshape(-1))
    return np.concatenate(out)


def train_arm(arm, X_train, y_train, X_val, y_val, seed):
    """Train one arm. Returns (model, best_val_auroc, best_epoch, last_epoch)."""
    set_seed(seed)

    model = AblationNet(arm, input_dim=X_train.shape[1]).to(DEVICE)

    train_loader = DataLoader(
        SpectraDataset(X_train, y_train),
        batch_size=BATCH_SIZE,
        sampler=get_weighted_sampler(y_train),
        drop_last=True,          # BatchNorm fails on a final batch of size 1
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    criterion = nn.BCEWithLogitsLoss()

    best_auroc, best_state, best_epoch = -np.inf, None, 0
    no_improve, last_epoch = 0, 0

    for epoch in range(EPOCHS):
        last_epoch = epoch + 1
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        val_auroc = roc_auc_score(y_val, predict_proba(model, X_val))

        if val_auroc > best_auroc:
            best_auroc, best_epoch, no_improve = val_auroc, epoch + 1, 0
            # Clone: state_dict() returns live tensors that the optimizer keeps
            # mutating, so an uncloned "best" would be overwritten.
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                break

    if best_state is None:
        raise RuntimeError(f"No checkpoint recorded for arm '{arm}' (seed {seed}).")
    model.load_state_dict(best_state)
    return model, best_auroc, best_epoch, last_epoch


def metrics(y_true, probs):
    preds = (probs >= THRESHOLD).astype(int)
    return {
        'AUROC': roc_auc_score(y_true, probs),
        'AP': average_precision_score(y_true, probs),
        'F1': f1_score(y_true, preds, zero_division=0),
        'Accuracy': accuracy_score(y_true, preds),
    }


# =============================================================================
# 5. Paired DeLong test
#
# Same implementation as benchmark_sota_baselines.py, so the numbers produced
# here are directly comparable with the published Table VI.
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
    covariance = s10 / m + s01 / n
    return aucs, covariance


def paired_delong_test(ground_truth, pred_a, pred_b):
    aucs, covariance = delong_roc_variance(ground_truth, [pred_a, pred_b])
    difference = aucs[0] - aucs[1]
    var_diff = covariance[0, 0] + covariance[1, 1] - 2.0 * covariance[0, 1]
    if var_diff <= 0:
        return np.nan, np.nan
    z = difference / np.sqrt(var_diff)
    return z, 2.0 * stats.norm.sf(abs(z))


def holm_adjust(p_values):
    """Holm step-down adjustment.

    For ordered raw values p_(1) <= ... <= p_(n), the adjusted value at rank i
    is the largest of (n - j + 1) * p_(j) for j <= i, capped at one. This is
    the procedure applied by hand to the six DeLong tests in the manuscript;
    running it here removes that manual step.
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
# 6. Run the ablation
# =============================================================================

def main():
    print("=" * 78)
    print("AMRNet input-gate ablation")
    print("=" * 78)
    print(f"Device        : {DEVICE}")
    print(f"Splits read   : {DATA_DIR}")
    print(f"Results written: {OUTPUT_DIR}")
    print(f"Seeds         : {SEEDS}")
    print(f"Protocol      : {EPOCHS} epochs max, batch {BATCH_SIZE}, patience {PATIENCE}")
    print(f"Total runs    : {len(ARMS)} arms x {len(PAIRS)} tasks x {len(SEEDS)} seeds "
          f"= {len(ARMS) * len(PAIRS) * len(SEEDS)}")
    if DEVICE.type == 'cpu':
        print("NOTE: no CUDA device found. This will be slow on CPU; reduce the seed "
              "count with AMRNET_ABLATION_SEEDS for a first look.")
    print()

    for arm in ARMS:
        probe = AblationNet(arm, input_dim=6000)
        print(f"  arm {arm:<11s} trainable parameters: {count_parameters(probe):>12,}")
        del probe
    print()

    per_seed_rows = []
    delong_rows = []

    for species, antibiotic in PAIRS:
        tag = f"{species}_{antibiotic}"
        npz_path = os.path.join(DATA_DIR, f"{tag}.npz")
        if not os.path.exists(npz_path):
            print(f"Skipping {tag}: {npz_path} not found. Run train_amrnet_driams_a.py first.")
            continue

        with np.load(npz_path) as data:
            X_train = data['X_train'].astype(np.float32)
            X_val = data['X_val'].astype(np.float32)
            X_test = data['X_test'].astype(np.float32)
            y_train = data['y_train'].reshape(-1)
            y_val = data['y_val'].reshape(-1)
            y_test = data['y_test'].reshape(-1)

        print("=" * 78)
        print(f"{species.replace('_', ' ')} / {antibiotic}")
        print(f"  train {len(y_train)} | val {len(y_val)} | test {len(y_test)} "
              f"(test resistant {int(y_test.sum())}, susceptible {int((y_test == 0).sum())})")
        print("=" * 78)

        # probs_by_seed[seed][arm] -> test-set probabilities, same record order
        probs_by_seed = {}

        for seed in SEEDS:
            probs_by_seed[seed] = {}
            for arm in ARMS:
                model, best_val, best_epoch, last_epoch = train_arm(
                    arm, X_train, y_train, X_val, y_val, seed
                )
                probs = predict_proba(model, X_test)
                probs_by_seed[seed][arm] = probs

                m = metrics(y_test, probs)
                per_seed_rows.append({
                    'Species': species.replace('_', ' '),
                    'Antibiotic': antibiotic,
                    'Arm': arm,
                    'Seed': seed,
                    'Parameters': count_parameters(model),
                    'Best_epoch': best_epoch,
                    'Last_epoch': last_epoch,
                    'Best_val_AUROC': best_val,
                    **m,
                })
                print(f"  seed {seed} | {arm:<11s} | val {best_val:.4f} (ep {best_epoch:>2d}) "
                      f"| test AUROC {m['AUROC']:.4f} | AP {m['AP']:.4f} "
                      f"| F1 {m['F1']:.4f} | acc {m['Accuracy']:.4f}")

                del model
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            # Per-record probabilities, so the tests below can be recomputed
            # without retraining.
            pd.DataFrame({
                'Test_index': np.arange(len(y_test)),
                'True_label': y_test,
                **{f'{arm}_probability': probs_by_seed[seed][arm] for arm in ARMS},
            }).to_csv(
                os.path.join(OUTPUT_DIR, f'{tag}_predictions_seed{seed}.csv'), index=False
            )

        # Paired DeLong on the median-AUROC seed of the reference arm, so the
        # tested run is neither the best nor the worst draw.
        ref_auroc = {s: roc_auc_score(y_test, probs_by_seed[s][REFERENCE_ARM]) for s in SEEDS}
        ordered = sorted(SEEDS, key=lambda s: ref_auroc[s])
        median_seed = ordered[len(ordered) // 2]
        print(f"  paired DeLong uses the median-AUROC seed for '{REFERENCE_ARM}': {median_seed} "
              f"(AUROC {ref_auroc[median_seed]:.4f})")

        for comparator in COMPARATORS:
            z, p = paired_delong_test(
                y_test,
                probs_by_seed[median_seed][REFERENCE_ARM],
                probs_by_seed[median_seed][comparator],
            )
            auc_ref = roc_auc_score(y_test, probs_by_seed[median_seed][REFERENCE_ARM])
            auc_cmp = roc_auc_score(y_test, probs_by_seed[median_seed][comparator])
            delong_rows.append({
                'Species': species.replace('_', ' '),
                'Antibiotic': antibiotic,
                'Reference': REFERENCE_ARM,
                'Comparator': comparator,
                'Seed': median_seed,
                'AUROC_reference': auc_ref,
                'AUROC_comparator': auc_cmp,
                'Delta_AUROC': auc_ref - auc_cmp,
                'z': z,
                'Raw_p': p,
            })
            print(f"    {REFERENCE_ARM} vs {comparator:<11s}: dAUROC {auc_ref - auc_cmp:+.6f} "
                  f"| z {z:+.4f} | raw p {p:.6f}")

        del X_train, X_val, X_test, y_train, y_val, y_test, probs_by_seed
        gc.collect()

    if not per_seed_rows:
        print("\nNo tasks were run. Nothing written.")
        return

    # ---- Per-seed table -----------------------------------------------------
    per_seed = pd.DataFrame(per_seed_rows)
    per_seed.to_csv(os.path.join(OUTPUT_DIR, 'ablation_gate_per_seed.csv'), index=False)

    # ---- Mean +/- SD across seeds ------------------------------------------
    grouped = per_seed.groupby(['Species', 'Antibiotic', 'Arm'], sort=False)
    summary = grouped[['AUROC', 'AP', 'F1', 'Accuracy']].agg(['mean', 'std'])
    summary.columns = [f'{metric}_{stat}' for metric, stat in summary.columns]
    summary = summary.reset_index()
    summary['N_seeds'] = grouped.size().values
    summary['Parameters'] = grouped['Parameters'].first().values
    for metric in ('AUROC', 'AP', 'F1', 'Accuracy'):
        summary[f'{metric}_report'] = (
            summary[f'{metric}_mean'].map('{:.4f}'.format)
            + ' ± '
            + summary[f'{metric}_std'].map('{:.4f}'.format)
        )
    summary.to_csv(os.path.join(OUTPUT_DIR, 'ablation_gate_summary.csv'), index=False)

    # ---- Holm across the whole family of paired tests ----------------------
    delong = pd.DataFrame(delong_rows)
    delong['Holm_p'] = holm_adjust(delong['Raw_p'].values)
    delong['Significant_0.05'] = delong['Holm_p'] < 0.05
    delong.to_csv(os.path.join(OUTPUT_DIR, 'ablation_gate_delong.csv'), index=False)

    # ---- Console summary ---------------------------------------------------
    print("\n" + "=" * 78)
    print(f"MEAN +/- SAMPLE SD ACROSS {len(SEEDS)} SEEDS")
    print("=" * 78)
    print(summary[['Species', 'Antibiotic', 'Arm', 'Parameters',
                   'AUROC_report', 'AP_report', 'F1_report', 'Accuracy_report']]
          .to_string(index=False))

    print("\n" + "=" * 78)
    print(f"PAIRED DELONG TESTS, HOLM-ADJUSTED OVER {len(delong)} COMPARISONS")
    print("=" * 78)
    print(delong[['Species', 'Antibiotic', 'Comparator', 'Seed',
                  'Delta_AUROC', 'z', 'Raw_p', 'Holm_p', 'Significant_0.05']]
          .to_string(index=False))

    print("\n" + "=" * 78)
    print("HOW TO READ THIS")
    print("=" * 78)
    print(
        "  gated vs nogate      : effect of removing the gate block together with\n"
        "                         its 36,006,000 parameters. A difference here is\n"
        "                         not attributable to gating on its own.\n"
        "  gated vs densematch  : effect of the gating mechanism at matched\n"
        "                         capacity. This is the controlled comparison.\n"
        "\n"
        "  If 'gated' does not exceed 'densematch', the multiplicative gate adds\n"
        "  nothing beyond capacity, and gate values should not be presented as an\n"
        "  interpretability signal.\n"
        "\n"
        "  Mean +/- SD across seeds describes run-to-run variation under one fixed\n"
        "  split. It is not a confidence interval, and the seeds share training\n"
        "  records, so the estimates are correlated. A nonsignificant DeLong result\n"
        "  does not establish equivalence."
    )
    print()
    print("Files written:")
    for name in ('ablation_gate_per_seed.csv', 'ablation_gate_summary.csv',
                 'ablation_gate_delong.csv'):
        print(f"  {os.path.join(OUTPUT_DIR, name)}")
    print(f"  {os.path.join(OUTPUT_DIR, '<task>_predictions_seed<seed>.csv')}  (per record)")


if __name__ == '__main__':
    main()
