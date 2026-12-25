# =============================================================================
# AMRNet: Multi-Center External Validation (DRIAMS-B) (corrected)
#
# Pipeline Overview:
#   Step 1: Extract DRIAMS-B spectral archive.
#   Step 2: Metadata parsing and label coalescing.
#   Step 3: Float32 spectral feature extraction.
#   Step 4: Phenotypic resistance label parsing.
#   Step 5: AMRNet model architecture definition.
#   Step 6: Cross-dataset evaluation (models trained on DRIAMS-A tested on DRIAMS-B).
#
# Fixes vs. the previous version:
#   1. DRIAMS-B is now standardised with the DRIAMS-A scaler (scaler_mean /
#      scaler_scale saved by train_amrnet_driams_a.py). Previously a new scaler
#      was fit on the B data itself, i.e. target-domain test statistics were
#      used. That variant is still reported, but clearly labelled
#      ("targetscaled", transductive), as a separate column.
#   2. NaN-safe, vectorised metadata coalescing; 'code' read as str.
#   3. Spectrum shape validation, duplicate-file warning, explicit alignment
#      check between metadata and spectra.
#   4. AUPRC, prevalence, 95% bootstrap CI for AUROC; single-class guard.
#   5. torch.load(weights_only=True); missing-antibiotic-column guard;
#      paths work outside Colab.
#
# NOTE: the checkpoints must come from the corrected training script. Older
# *_model.pt files hold last-epoch weights (best_state was never cloned) and
# the .npz files then lack the scaler statistics.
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
from torch.utils.data import Dataset, DataLoader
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

TARGET_SPECIES = ['Escherichia coli', 'Klebsiella pneumoniae', 'Staphylococcus aureus']
SPECIES_ANTIBIOTICS = {
    'Escherichia coli': 'Ciprofloxacin',
    'Klebsiella pneumoniae': 'Ceftriaxone',
    'Staphylococcus aureus': 'Oxacillin',
}

IN_COLAB = os.path.exists('/content/drive/MyDrive')
ROOT = os.environ.get('AMRNET_ROOT', '/content/drive/MyDrive/TL-MALDI-AMR')   # project folder on Drive
if IN_COLAB:
    # Default DRIAMS-B location: the folder holding id/ and binned_6000/ on Drive.
    WORK_DIR = os.environ.get('AMRNET_WORK_DIR_B', os.path.join(ROOT, 'data', 'DRIAMS-B-new'))
    SAVE_DIR_A = os.environ.get('AMRNET_SAVE_DIR', os.path.join(ROOT, 'processed_v2'))
    SAVE_DIR_B = os.environ.get('AMRNET_SAVE_DIR_B', os.path.join(ROOT, 'processed_v2_driamsB'))
    ZIP_PATH_B = os.environ.get('AMRNET_ZIP_PATH_B', os.path.join(ROOT, 'data', 'DRIAMS-B.zip'))
else:
    _base = os.environ.get('AMRNET_BASE', './amrnet_data')
    WORK_DIR = os.environ.get('AMRNET_WORK_DIR_B', os.path.join(_base, 'DRIAMS_B'))
    SAVE_DIR_A = os.environ.get('AMRNET_SAVE_DIR', os.path.join(_base, 'processed'))
    SAVE_DIR_B = os.environ.get('AMRNET_SAVE_DIR_B', os.path.join(_base, 'processed_driamsB'))
    ZIP_PATH_B = os.environ.get('AMRNET_ZIP_PATH_B', os.path.join(_base, 'DRIAMS-B.zip'))

os.makedirs(SAVE_DIR_B, exist_ok=True)


# =============================================================================
# Step 1: Extract DRIAMS-B Spectral Archive
# =============================================================================
def find_driams_root(base, max_depth=4):
    """Directory (at most max_depth levels below base) that holds both 'id' and
    'binned_6000'. Handles DRIAMS-B/, DRIAMS/DRIAMS-B/ and flat archive layouts."""
    if not os.path.isdir(base):
        return None
    base_depth = base.rstrip(os.sep).count(os.sep)
    for dirpath, dirnames, _ in os.walk(base):
        if dirpath.count(os.sep) - base_depth > max_depth:
            dirnames[:] = []
            continue
        if 'id' in dirnames and 'binned_6000' in dirnames:
            return dirpath
    return None

DRIAMS_B_ROOT = find_driams_root(WORK_DIR)
EXTRACTED_FROM = 'already-extracted folder (no extraction this run)'

if DRIAMS_B_ROOT is None:
    # Nothing usable in WORK_DIR yet: extract the archive (zip or tar.gz).
    if 'AMRNET_ZIP_PATH_B' not in os.environ:
        raise FileNotFoundError(
            f"No DRIAMS-B data (a folder containing id/ and binned_6000/) found under {WORK_DIR}. "
            f"Set AMRNET_WORK_DIR_B to the folder that holds them, or set AMRNET_ZIP_PATH_B to an "
            f"archive (.zip or .tar.gz) so it can be extracted. (Refusing to fall back to the "
            f"default zip {ZIP_PATH_B}, which may be a partial copy.)"
        )
    if not os.path.exists(ZIP_PATH_B):
        raise FileNotFoundError(f"Archive not found: {ZIP_PATH_B}")
    size_gb = os.path.getsize(ZIP_PATH_B) / 1e9
    print(f"Extracting {ZIP_PATH_B} ({size_gb:.2f} GB) to {WORK_DIR} ...")
    EXTRACTED_FROM = f"{ZIP_PATH_B} ({size_gb:.2f} GB)"
    if size_gb < 1.0:
        print("WARNING: the official DRIAMS_B archive is ~3.7 GB; this one is much smaller and "
              "probably holds only a subset of the spectra.")
    os.makedirs(WORK_DIR, exist_ok=True)
    if ZIP_PATH_B.endswith(('.tar.gz', '.tgz')):
        import tarfile
        with tarfile.open(ZIP_PATH_B, 'r:gz') as tf:          # single streaming pass
            for m in tf:
                parts = m.name.split('/')
                if 'id' in parts or 'binned_6000' in parts:
                    try:
                        tf.extract(m, WORK_DIR, filter='data')
                    except TypeError:                          # older Python without 'filter'
                        tf.extract(m, WORK_DIR)
    else:
        with zipfile.ZipFile(ZIP_PATH_B, 'r') as zf:
            zf.extractall(WORK_DIR)
    print("DRIAMS-B extraction complete.")
    DRIAMS_B_ROOT = find_driams_root(WORK_DIR)
else:
    print("Dataset already extracted, skipping.")

if DRIAMS_B_ROOT is None:
    raise FileNotFoundError(f"Could not locate id/ and binned_6000/ under {WORK_DIR}")
n_spec = sum(len(f) for _, _, f in os.walk(os.path.join(DRIAMS_B_ROOT, 'binned_6000')))
print(f"Using DRIAMS-B root: {DRIAMS_B_ROOT} ({n_spec} spectrum files)")


# =============================================================================
# Step 2: Metadata Parsing and Coalescing
# =============================================================================
id_path = os.path.join(DRIAMS_B_ROOT, 'id')
id_files = glob.glob(os.path.join(id_path, '**', '*.csv'), recursive=True)
print(f"Found {len(id_files)} DRIAMS-B metadata files")

# Read 'code' as str so hex-like IDs (e.g. '123e45') are not parsed as floats.
meta = pd.concat(
    [pd.read_csv(f, low_memory=False, dtype={'code': str}) for f in id_files],
    ignore_index=True
)
meta['code'] = meta['code'].astype(str).str.strip().str.lower()   # match filenames robustly

def coalesce_metadata(df):
    """One row per 'code': first non-missing value per column (missing = NaN or
    '-'). GroupBy.first() skips NaN, so '-' is mapped to NaN first. Columns are
    coalesced independently across duplicate rows."""
    return df.where(df != '-', np.nan).groupby('code', as_index=False).first()

meta = coalesce_metadata(meta)

meta_filtered = meta[meta['species'].isin(TARGET_SPECIES)].copy()
print(meta_filtered['species'].value_counts())

del meta
gc.collect()


# =============================================================================
# Step 3: Spectral Extraction (float32)
# =============================================================================
binned_path = os.path.join(DRIAMS_B_ROOT, 'binned_6000')
binned_files = glob.glob(os.path.join(binned_path, '**', '*.txt'), recursive=True)
code_to_file, n_dupes = {}, 0
for f in binned_files:
    c = os.path.splitext(os.path.basename(f))[0].strip().lower()
    if c in code_to_file:
        n_dupes += 1
        continue
    code_to_file[c] = f
if n_dupes:
    print(f"WARNING: {n_dupes} duplicate spectrum filenames found; first occurrence kept.")

matched_codes = [c for c in meta_filtered['code'] if c in code_to_file]
print(f"{len(matched_codes)} / {len(meta_filtered)} metadata records matched with spectral files.")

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

# ---- Early diagnostics: spectrum files vs. metadata codes ------------------
MIN_MATCH_RATE = float(os.environ.get('AMRNET_MIN_MATCH_RATE', '0.5'))
match_rate = len(matched_codes) / max(len(meta_filtered), 1)   # all target-species rows (informational)

# What matters for evaluation is coverage of the LABELLED isolates (R/S for the study antibiotic):
# metadata rows without a label for that antibiotic are never evaluated, so a missing spectrum
# for them costs nothing.
labelled_cov, lab_rows, lab_hit = {}, 0, 0
for _sp, _ab in SPECIES_ANTIBIOTICS.items():
    if _ab not in meta_filtered.columns:
        continue
    _m = ((meta_filtered['species'] == _sp) & meta_filtered[_ab].apply(parse_label).notna()).values
    _n, _h = int(_m.sum()), int((_m & meta_filtered['code'].isin(code_to_file).values).sum())
    labelled_cov[_sp] = _h / _n if _n else float('nan')
    lab_rows += _n
    lab_hit += _h
labelled_rate = lab_hit / max(lab_rows, 1)
print(f"Spectrum files found on disk: {len(binned_files)} | all target-species records with a spectrum: "
      f"{100*match_rate:.1f}% | LABELLED records with a spectrum: {100*labelled_rate:.1f}% "
      f"({lab_hit}/{lab_rows})")
for _sp, _c in labelled_cov.items():
    print(f"    {_sp} / {SPECIES_ANTIBIOTICS[_sp]}: {100*_c:.1f}% of labelled isolates have a spectrum")
if labelled_rate < MIN_MATCH_RATE:
    ex_codes = list(meta_filtered['code'].head(5))
    ex_files = [os.path.basename(f) for f in binned_files[:5]]
    raise RuntimeError(
        f"Only {lab_hit} / {lab_rows} LABELLED metadata records have a spectrum file "
        f"[data source: {EXTRACTED_FROM}; official DRIAMS_B.tar.gz is ~3.7 GB]. "
        f"(spectrum files on disk: {len(binned_files)}, searched in {binned_path}).\n"
        f"  example metadata codes : {ex_codes}\n"
        f"  example spectrum files : {ex_files}\n"
        f"Likely causes: (1) the archive was only partly extracted/copied (re-extract it, "
        f"preferably to local disk, not Drive); (2) the folder holds a subset of the spectra; "
        f"(3) a different filename format than '<code>.txt'. Fix this before training. "
        f"(Set AMRNET_MIN_MATCH_RATE to override; checked against labelled-isolate coverage.)"
    )

N_BINS = 6000
n_samples = len(matched_codes)
X_spectra_B = np.empty((n_samples, N_BINS), dtype=np.float32)

for i, code in enumerate(matched_codes):
    fpath = code_to_file[code]
    arr = np.loadtxt(fpath, skiprows=1, dtype=np.float32)
    if arr.ndim != 2 or arr.shape != (N_BINS, 2):
        raise ValueError(f"Unexpected spectrum shape {arr.shape} in {fpath}; expected ({N_BINS}, 2).")
    X_spectra_B[i, :] = arr[:, 1]
    if i % 2000 == 0:
        print(f"  Loaded {i}/{n_samples}")

np.save(os.path.join(SAVE_DIR_B, 'X_spectra.npy'), X_spectra_B)
np.save(os.path.join(SAVE_DIR_B, 'spectra_codes.npy'), np.array(matched_codes))

# Explicitly align metadata rows with spectra rows.
meta_matched_B = meta_filtered.set_index('code').loc[matched_codes].reset_index()
assert (meta_matched_B['code'].values == np.array(matched_codes)).all(), \
    "Metadata and spectra are not in the same order."
meta_matched_B.to_csv(os.path.join(SAVE_DIR_B, 'meta_matched.csv'), index=False)

del meta_filtered, code_to_file, binned_files
gc.collect()


# =============================================================================
# Step 4: Phenotypic Resistance Label Parsing
# =============================================================================
# (parse_label is defined above, before the coverage check.)


# =============================================================================
# Step 5: Dataset Loader and AMRNet Architecture
# =============================================================================
class SpectraDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
    def __len__(self): return len(self.y)
    def __getitem__(self, idx): return self.X[idx], self.y[idx]

class AMRNet(nn.Module):
    def __init__(self, input_dim=6000, hidden_dims=(1024, 256, 64), dropout=0.3):
        super().__init__()
        # Dense, input-dependent gate (Linear 6000x6000 + sigmoid).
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
# Step 6: Cross-Dataset Validation (DRIAMS-A Models on DRIAMS-B)
# =============================================================================
def predict_probs(model, X):
    model.eval()
    loader = DataLoader(SpectraDataset(X, np.zeros(len(X))), batch_size=64)
    probs = []
    with torch.no_grad():
        for xb, _ in loader:
            probs.append(torch.sigmoid(model(xb.to(DEVICE))).cpu().numpy().flatten())
    return np.concatenate(probs)

def bootstrap_auroc_ci(y_true, probs, n_boot=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    n, vals = len(y_true), []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        vals.append(roc_auc_score(y_true[idx], probs[idx]))
    if not vals:
        return (np.nan, np.nan)
    return tuple(np.percentile(vals, [2.5, 97.5]))

def score(y_true, probs):
    if len(np.unique(y_true)) < 2:
        return {'AUROC': np.nan, 'AUROC_CI_low': np.nan, 'AUROC_CI_high': np.nan,
                'AUPRC': np.nan, 'F1': np.nan, 'Accuracy': np.nan}
    # NOTE: threshold 0.5; probabilities from a sampler-balanced model over-predict
    # resistance, so rely on AUROC/AUPRC rather than F1/Accuracy.
    preds = (probs >= 0.5).astype(int)
    lo, hi = bootstrap_auroc_ci(y_true, probs)
    return {
        'AUROC': roc_auc_score(y_true, probs),
        'AUROC_CI_low': lo, 'AUROC_CI_high': hi,
        'AUPRC': average_precision_score(y_true, probs),
        'F1': f1_score(y_true, preds, zero_division=0),
        'Accuracy': accuracy_score(y_true, preds),
    }

cross_dataset_results = {}

for species, ab in SPECIES_ANTIBIOTICS.items():
    if ab not in meta_matched_B.columns:
        print(f"Antibiotic column '{ab}' not present in DRIAMS-B metadata, skipping {species}.")
        continue

    mask = (meta_matched_B['species'] == species).values
    positions = np.where(mask)[0]
    labels = meta_matched_B.iloc[positions][ab].apply(parse_label)
    valid = labels.notna().values
    idx = positions[valid]

    if len(idx) == 0:
        print(f"No valid {species}/{ab} records in DRIAMS-B, skipping.")
        continue

    X_b = X_spectra_B[idx]
    y_b = labels[valid].astype(int).values

    tag = f"{species.replace(' ', '_')}_{ab}"
    model_path = os.path.join(SAVE_DIR_A, f'{tag}_model.pt')
    npz_path = os.path.join(SAVE_DIR_A, f'{tag}.npz')
    if not os.path.exists(model_path):
        print(f"Model checkpoint not found for {tag}, skipping.")
        continue

    model = AMRNet(input_dim=N_BINS).to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE, weights_only=True))

    row = {'n': len(y_b), 'prevalence_R': float(y_b.mean()),
           'labelled_coverage': float(labelled_cov.get(species, float('nan')))}   # labelled isolates with a spectrum

    # (a) Primary result: DRIAMS-A scaler applied to DRIAMS-B (no target statistics).
    a_scaler_ok = False
    if os.path.exists(npz_path):
        with np.load(npz_path) as d:
            if 'scaler_mean' in d.files and 'scaler_scale' in d.files:
                mean, scale = d['scaler_mean'], d['scaler_scale']
                X_b_A = ((X_b - mean) / scale).astype(np.float32)
                row.update(score(y_b, predict_probs(model, X_b_A)))
                a_scaler_ok = True
    if not a_scaler_ok:
        print(f"WARNING: no DRIAMS-A scaler statistics for {tag}. Re-run the corrected "
              f"train_amrnet_driams_a.py. Reporting only the target-scaled variant.")

    # (b) Secondary, transductive variant: scaler fit on the DRIAMS-B data itself
    # (uses target-domain statistics; NOT a strict no-adaptation external test).
    X_b_T = StandardScaler().fit_transform(X_b).astype(np.float32)
    for k, v in score(y_b, predict_probs(model, X_b_T)).items():
        row[f'{k}_targetscaled'] = v

    cross_dataset_results[(species, ab)] = row
    print(f"\n{species} / {ab} — DRIAMS-B Evaluation ({len(y_b)} isolates): {row}")

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

_low = {k: v for k, v in labelled_cov.items() if v < 0.9}
if _low:
    print("\nNOTE: some cohorts miss spectra for many labelled isolates: "
          + ", ".join(f"{k} ({100*v:.0f}%)" for k, v in _low.items())
          + ". Those results cover a PARTIAL cohort; report n and the coverage.")
else:
    print("\nCoverage check: all (or nearly all) labelled isolates of each evaluated cohort have a spectrum; "
          "n in the table is the full labelled cohort available in the metadata.")
cross_df = pd.DataFrame(cross_dataset_results).T
cross_df.index.names = ['species', 'antibiotic']
print("\nCross-Dataset Validation Summary:")
print(cross_df)
out_csv = os.path.join(SAVE_DIR_B, 'cross_dataset_A_to_B_results.csv')
cross_df.to_csv(out_csv)
print(f"Results saved to {out_csv}")
