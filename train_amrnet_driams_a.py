# =============================================================================
# AMRNet: End-to-End Data Processing & Model Training Pipeline (corrected)
#
# Pipeline Overview:
#   Step 1: Extract DRIAMS-A spectral archive.
#   Step 2: Metadata parsing and label coalescing.
#   Step 3: Float32 spectral feature extraction.
#   Step 4: Phenotypic resistance label parsing.
#   Step 5: Per-cohort train/val/test partitioning & .npz export.
#   Step 6: SpectraDataset and AMRNet model architecture definition.
#   Step 7: Model training loop, early stopping, and held-out evaluation.
#
# Fixes vs. the previous version:
#   1. best_state is now a CLONED copy, so early stopping really restores the
#      best-validation checkpoint (previously it silently kept the last epoch).
#   2. coalesce_value treated NaN as a valid value; missing values (NaN or '-')
#      are now handled correctly (and the groupby is vectorised).
#   3. drop_last=True on the training loader (BatchNorm crashes on a final
#      batch of size 1).
#   4. Weighted sampler now used (USE_WEIGHTED_SAMPLER) to match the CV and
#      benchmark scripts and the README.
#   5. The fitted StandardScaler statistics are saved in each .npz
#      (scaler_mean / scaler_scale) so DRIAMS-B can be normalised with the
#      DRIAMS-A scaler instead of refitting on B.
#   6. 'code' is read as a string (avoids hex-like IDs becoming floats), the
#      spectrum shape is validated, duplicate spectrum files are reported.
#   7. allow_pickle removed; CUDA seeded; AUPRC reported; paths are no longer
#      Colab-only (override with AMRNET_BASE / env vars).
# =============================================================================

import os
import re
import gc
import glob
import zipfile
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, accuracy_score

try:
    from google.colab import drive
    drive.mount('/content/drive')
except ImportError:
    pass

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")

TARGET_SPECIES = ['Escherichia coli', 'Klebsiella pneumoniae', 'Staphylococcus aureus']
SPECIES_ANTIBIOTICS = {
    'Escherichia coli': ['Ciprofloxacin'],
    'Klebsiella pneumoniae': ['Ceftriaxone'],
    'Staphylococcus aureus': ['Oxacillin'],
}

USE_WEIGHTED_SAMPLER = True   # inverse-class-frequency sampling (as in CV / benchmark)

# --- Paths: Colab defaults (unchanged, so the other scripts still find the
# outputs), with local fallbacks and environment-variable overrides. ---------
IN_COLAB = os.path.exists('/content/drive/MyDrive')
ROOT = os.environ.get('AMRNET_ROOT', '/content/drive/MyDrive/TL-MALDI-AMR')   # project folder on Drive
if IN_COLAB:
    # WORK_DIR is the folder that CONTAINS DRIAMS-A (with id/ and binned_6000/ inside).
    WORK_DIR = os.environ.get('AMRNET_WORK_DIR', os.path.join(ROOT, 'data'))
    SAVE_DIR = os.environ.get('AMRNET_SAVE_DIR', os.path.join(ROOT, 'processed_v2'))
    _zip_candidates = [os.path.join(ROOT, 'data', 'DRIAMS-A.zip'),
                       os.path.join(ROOT, 'data', 'driams.zip'),
                       '/content/drive/MyDrive/driams.zip']
    ZIP_PATH = os.environ.get('AMRNET_ZIP_PATH') or \
        next((p for p in _zip_candidates if os.path.exists(p)), _zip_candidates[0])
else:
    _base = os.environ.get('AMRNET_BASE', './amrnet_data')
    WORK_DIR = os.environ.get('AMRNET_WORK_DIR', os.path.join(_base, 'DRIAMS'))
    SAVE_DIR = os.environ.get('AMRNET_SAVE_DIR', os.path.join(_base, 'processed'))
    ZIP_PATH = os.environ.get('AMRNET_ZIP_PATH', os.path.join(_base, 'driams.zip'))
os.makedirs(SAVE_DIR, exist_ok=True)


# =============================================================================
# Step 1: Extract DRIAMS-A Spectral Archive
# =============================================================================
def _a_ready():
    # Extracted only if the spectra and metadata folders exist (a lone 'processed'
    # folder inside DRIAMS-A does not count).
    base = os.path.join(WORK_DIR, 'DRIAMS-A')
    return os.path.isdir(os.path.join(base, 'id')) and os.path.isdir(os.path.join(base, 'binned_6000'))

if not _a_ready():
    if not os.path.exists(ZIP_PATH):
        raise FileNotFoundError(
            f"DRIAMS-A is not extracted under {WORK_DIR} and the archive was not found: {ZIP_PATH}. "
            f"Set AMRNET_WORK_DIR (folder containing DRIAMS-A/id and DRIAMS-A/binned_6000) "
            f"or AMRNET_ZIP_PATH."
        )
    with zipfile.ZipFile(ZIP_PATH, 'r') as zf:
        zf.extractall(WORK_DIR)
    print("Extraction complete.")
    if not _a_ready():
        raise FileNotFoundError(
            f"After extraction, {WORK_DIR}/DRIAMS-A/id and /binned_6000 were not found. "
            f"The archive may be nested one level deeper; point AMRNET_WORK_DIR at the folder "
            f"that contains DRIAMS-A."
        )
else:
    print("Dataset already extracted, skipping.")


# =============================================================================
# Step 2: Metadata Parsing and Coalescing
# =============================================================================
id_path = os.path.join(WORK_DIR, 'DRIAMS-A', 'id')
id_files = glob.glob(os.path.join(id_path, '**', '*.csv'), recursive=True)
print(f"Found {len(id_files)} metadata files")

# Read 'code' as str so IDs like '123e45' are not parsed as floats.
meta = pd.concat(
    [pd.read_csv(f, low_memory=False, dtype={'code': str}) for f in id_files],
    ignore_index=True
)
meta['code'] = meta['code'].astype(str).str.strip().str.lower()   # match filenames robustly

def coalesce_metadata(df):
    """One row per 'code': for every column take the first non-missing value
    (missing = NaN or '-'). Vectorised equivalent of the old per-column
    coalesce_value(); GroupBy.first() skips NaN, so '-' is mapped to NaN first.
    Note: columns are coalesced independently across duplicate rows."""
    return df.where(df != '-', np.nan).groupby('code', as_index=False).first()

meta = coalesce_metadata(meta)

meta_filtered = meta[meta['species'].isin(TARGET_SPECIES)].copy()
print(meta_filtered['species'].value_counts())

del meta
gc.collect()


# =============================================================================
# Step 3: Spectral Extraction (float32)
# =============================================================================
binned_path = os.path.join(WORK_DIR, 'DRIAMS-A', 'binned_6000')
binned_files = glob.glob(os.path.join(binned_path, '**', '*.txt'), recursive=True)
code_to_file = {}
n_dupes = 0
for f in binned_files:
    c = os.path.splitext(os.path.basename(f))[0].strip().lower()
    if c in code_to_file:
        n_dupes += 1          # same code in several folders: keep the first
        continue
    code_to_file[c] = f
if n_dupes:
    print(f"WARNING: {n_dupes} duplicate spectrum filenames found; first occurrence kept.")

matched_codes = [c for c in meta_filtered['code'] if c in code_to_file]
print(f"{len(matched_codes)} / {len(meta_filtered)} metadata records matched with spectral files.")

# ---- Early diagnostics: spectrum files vs. metadata codes ------------------
MIN_MATCH_RATE = float(os.environ.get('AMRNET_MIN_MATCH_RATE', '0.5'))
match_rate = len(matched_codes) / max(len(meta_filtered), 1)
print(f"Spectrum files found on disk: {len(binned_files)} | match rate: {100*match_rate:.1f}%")
if match_rate < MIN_MATCH_RATE:
    ex_codes = list(meta_filtered['code'].head(5))
    ex_files = [os.path.basename(f) for f in binned_files[:5]]
    raise RuntimeError(
        f"Only {len(matched_codes)} / {len(meta_filtered)} metadata records have a spectrum file "
        f"(spectrum files on disk: {len(binned_files)}, searched in {binned_path}).\n"
        f"  example metadata codes : {ex_codes}\n"
        f"  example spectrum files : {ex_files}\n"
        f"Likely causes: (1) the archive was only partly extracted/copied (re-extract it, "
        f"preferably to local disk, not Drive); (2) the folder holds a subset of the spectra; "
        f"(3) a different filename format than '<code>.txt'. Fix this before training. "
        f"(Set AMRNET_MIN_MATCH_RATE to override.)"
    )

N_BINS = 6000
n_samples = len(matched_codes)
X_spectra = np.empty((n_samples, N_BINS), dtype=np.float32)

# Linear m/z coordinate grid: 6,000 bins, 3 Da bin width (2,000 to 20,000 Da)
mz_axis = 2000.0 + np.arange(N_BINS, dtype=np.float32) * 3.0

for i, code in enumerate(matched_codes):
    fpath = code_to_file[code]
    arr = np.loadtxt(fpath, skiprows=1, dtype=np.float32)
    if arr.ndim != 2 or arr.shape != (N_BINS, 2):
        raise ValueError(f"Unexpected spectrum shape {arr.shape} in {fpath}; expected ({N_BINS}, 2).")
    X_spectra[i, :] = arr[:, 1]
    if i % 2000 == 0:
        print(f"  Loaded {i}/{n_samples}")

np.save(os.path.join(SAVE_DIR, 'X_spectra.npy'), X_spectra)
np.save(os.path.join(SAVE_DIR, 'spectra_codes.npy'), np.array(matched_codes))
np.save(os.path.join(SAVE_DIR, 'mz_axis.npy'), mz_axis)

meta_matched = meta_filtered[meta_filtered['code'].isin(matched_codes)].copy()
meta_matched = meta_matched.set_index('code').loc[matched_codes].reset_index()
meta_matched.to_csv(os.path.join(SAVE_DIR, 'meta_matched.csv'), index=False)

del meta_filtered, code_to_file, binned_files
gc.collect()


# =============================================================================
# Step 4: Phenotypic Resistance Label Parsing
# =============================================================================
def parse_label(raw_value):
    if pd.isna(raw_value) or raw_value == '-':
        return None
    val = str(raw_value).strip()
    if val == 'R':
        return 1
    if val == 'S':
        return 0
    if val == 'I':
        return None
    tokens = re.findall(r'([RSI])\(\d+\)', val)
    if not tokens:
        return None
    if 'R' in tokens:
        return 1
    if 'S' in tokens:
        return 0
    return None


# =============================================================================
# Step 5: Cohort Partitioning, Normalization, & .npz Export
# =============================================================================
X_spectra = np.load(os.path.join(SAVE_DIR, 'X_spectra.npy'))
meta_matched = pd.read_csv(
    os.path.join(SAVE_DIR, 'meta_matched.csv'), low_memory=False, dtype={'code': str}
)
spectra_codes = np.load(os.path.join(SAVE_DIR, 'spectra_codes.npy'))

# Rows of meta_matched and X_spectra were written in the same order; verify it.
assert len(meta_matched) == X_spectra.shape[0], "Metadata and spectra count mismatch."
assert (meta_matched['code'].astype(str).values == spectra_codes.astype(str)).all(), \
    "Metadata and spectra are not in the same order."

def build_and_save_dataset(species, antibiotic, X_spectra, meta_matched, save_dir):
    meta_matched = meta_matched.reset_index(drop=True)
    mask = (meta_matched['species'] == species).values
    species_positions = np.where(mask)[0]

    labels = meta_matched.loc[species_positions, antibiotic].apply(parse_label)
    valid_mask = labels.notna().values
    idx = species_positions[valid_mask]

    X = X_spectra[idx]
    y = labels[valid_mask].astype(int).values

    counts = np.bincount(y, minlength=2) if len(y) else np.array([0, 0])
    if len(y) == 0 or counts.min() < 10:
        print(f"SKIPPING {species} / {antibiotic}: {len(y)} labelled samples "
              f"(susceptible={counts[0]}, resistant={counts[1]}); need >= 10 per class.")
        return

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=SEED
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=SEED
    )

    # Scaler is fit on the training split only.
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_val = scaler.transform(X_val).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)

    tag = f"{species.replace(' ', '_')}_{antibiotic}"
    np.savez(
        os.path.join(save_dir, f'{tag}.npz'),
        X_train=X_train, y_train=y_train,
        X_val=X_val, y_val=y_val,
        X_test=X_test, y_test=y_test,
        # Saved so external cohorts (DRIAMS-B) can reuse the DRIAMS-A scaling.
        scaler_mean=scaler.mean_.astype(np.float32),
        scaler_scale=scaler.scale_.astype(np.float32),
    )
    print(f"Saved {tag}.npz (Train: {len(y_train)}, Val: {len(y_val)}, Test: {len(y_test)})")

for species, antibiotics in SPECIES_ANTIBIOTICS.items():
    for ab in antibiotics:
        build_and_save_dataset(species, ab, X_spectra, meta_matched, SAVE_DIR)

del X_spectra, meta_matched
gc.collect()


# =============================================================================
# Step 6: Dataset Loader and AMRNet Architecture
# =============================================================================
class SpectraDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
    def __len__(self): return len(self.y)
    def __getitem__(self, idx): return self.X[idx], self.y[idx]

def get_weighted_sampler(y):
    """Inverse class-frequency sampler to rebalance imbalanced batches."""
    y_int = np.asarray(y).astype(int)
    class_counts = np.bincount(y_int)
    class_weights = 1.0 / np.maximum(class_counts, 1)
    sample_weights = class_weights[y_int]
    return WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.float),
        num_samples=len(sample_weights),
        replacement=True,
    )

class AMRNet(nn.Module):
    def __init__(self, input_dim=6000, hidden_dims=(1024, 256, 64), dropout=0.3):
        super().__init__()
        # NOTE: this is a dense, input-dependent gate (Linear 6000x6000), not a
        # single per-bin weight vector.
        self.attention = nn.Sequential(nn.Linear(input_dim, input_dim), nn.Sigmoid())
        layers, prev_dim = [], input_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev_dim, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            prev_dim = h
        self.backbone = nn.Sequential(*layers)
        self.classifier = nn.Linear(prev_dim, 1)

    def forward(self, x, return_attention=False):
        attn_weights = self.attention(x)
        features = self.backbone(x * attn_weights)
        logits = self.classifier(features).squeeze(-1)
        return (logits, attn_weights) if return_attention else logits


# =============================================================================
# Step 7: Training Loop, Early Stopping, and Model Evaluation
# =============================================================================
def train_model(X_train, y_train, X_val, y_val, epochs=50, batch_size=32, lr=1e-3, patience=15):
    if USE_WEIGHTED_SAMPLER:
        train_loader = DataLoader(
            SpectraDataset(X_train, y_train), batch_size=batch_size,
            sampler=get_weighted_sampler(y_train), drop_last=True
        )
    else:
        train_loader = DataLoader(
            SpectraDataset(X_train, y_train), batch_size=batch_size,
            shuffle=True, drop_last=True
        )
    val_loader = DataLoader(SpectraDataset(X_val, y_val), batch_size=batch_size)

    model = AMRNet(input_dim=X_train.shape[1]).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    criterion = nn.BCEWithLogitsLoss()
    best_auroc, best_state = -1.0, None
    no_improve = 0

    for epoch in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        val_probs, val_true = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                val_probs.extend(torch.sigmoid(model(xb.to(DEVICE))).cpu().numpy())
                val_true.extend(yb.numpy())
        val_auroc = roc_auc_score(val_true, val_probs)

        if val_auroc > best_auroc:
            best_auroc, no_improve = val_auroc, 0
            # FIX: clone -- state_dict() alone returns live references that the
            # optimizer keeps modifying, so the "best" state would be overwritten.
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_auroc

def evaluate_model(model, X_test, y_test):
    model.eval()
    loader = DataLoader(SpectraDataset(X_test, y_test), batch_size=64)
    probs, true = [], []
    with torch.no_grad():
        for xb, yb in loader:
            probs.extend(torch.sigmoid(model(xb.to(DEVICE))).cpu().numpy())
            true.extend(yb.numpy())
    probs = np.array(probs)
    preds = (probs >= 0.5).astype(int)
    # NOTE: with the weighted sampler the model is trained on a balanced prior,
    # so 0.5 over-predicts the resistant class; AUROC/AUPRC are threshold-free.
    return {
        'AUROC': roc_auc_score(true, probs),
        'AUPRC': average_precision_score(true, probs),
        'F1': f1_score(true, preds, zero_division=0),
        'Accuracy': accuracy_score(true, preds)
    }

results = {}
for species, antibiotics in SPECIES_ANTIBIOTICS.items():
    for ab in antibiotics:
        tag = f"{species.replace(' ', '_')}_{ab}"
        npz_path = os.path.join(SAVE_DIR, f'{tag}.npz')
        if not os.path.exists(npz_path):
            continue

        data = np.load(npz_path)
        print(f"\nTraining AMRNet: {species} / {ab}")
        model, best_val_auroc = train_model(
            data['X_train'], data['y_train'], data['X_val'], data['y_val']
        )
        print(f"Best validation AUROC: {best_val_auroc:.4f}")
        metrics = evaluate_model(model, data['X_test'], data['y_test'])
        results[(species, ab)] = metrics
        print(f"Results: {metrics}")

        torch.save(model.state_dict(), os.path.join(SAVE_DIR, f'{tag}_model.pt'))
        del model, data
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

results_df = pd.DataFrame(results).T
results_df.index.names = ['species', 'antibiotic']
print("\nBenchmark Summary:")
print(results_df)
results_df.to_csv(os.path.join(SAVE_DIR, 'amrnet_pipeline_results.csv'))
