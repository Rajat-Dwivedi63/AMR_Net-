# =============================================================================
# card_mass_tolerance_sweep.py (revised, v3)
# Section V-E: Mass-Tolerance Sensitivity Analysis (±1, ±3, ±5, ±15 Da)
# Uses pre-computed mass_diff_da from card_aro_lookup.csv
#
# What this script does
#   * Species-filtered CARD matching per cohort.
#   * Two attention-gate saliency scores (NOT causal explanations):
#       R_mean    : mean gate over resistant test isolates
#       R_minus_S : mean gate over resistant minus mean gate over susceptible
#   * THREE null models for the number of distinct CARD genes hit by the
#     K = 1% most salient bins:
#       uniform        : K bins drawn uniformly from all 6,000 (PRIMARY baseline)
#       region_matched : same number of bins per broad m/z region as observed
#                        (controls for CARD matches / attention being
#                        concentrated in certain mass ranges)
#       cluster_shift  : the observed salient set is circularly shifted as a
#                        whole by a random offset (preserves its clustering /
#                        contiguity, so it is the right null if the salient
#                        bins form a few peaks)
#   * Raw empirical p-values AND Benjamini-Hochberg FDR-adjusted p-values,
#     computed within each null model across all cohort x saliency x tolerance
#     tests (up to 24).
#
# Input validation: bin_index in [0, 5999], mass_diff_da non-negative (it is
# already an absolute difference: np.abs() in 3_card_aro_ontology_lookup.py),
# no missing genes/species.
#
# NOTE: checkpoints must come from the corrected train_amrnet_driams_a.py
# (older *_model.pt files hold last-epoch weights).
# =============================================================================

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

try:
    from google.colab import drive
    drive.mount('/content/drive')
except ImportError:
    pass

SEED = 42
N_PERM = 10000
N_BINS = 6000
TOP_FRACTION = 0.01
K_TOP = int(round(TOP_FRACTION * N_BINS))      # 60 bins
REGION_WIDTH_BINS = 600                        # 600 bins = 1,800 Da per region
N_REGIONS = int(np.ceil(N_BINS / REGION_WIDTH_BINS))

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

ROOT = os.environ.get('AMRNET_ROOT', '/content/drive/MyDrive/TL-MALDI-AMR')   # project folder on Drive
if os.path.exists('/content/drive/MyDrive'):
    DATA_DIR = os.environ.get('AMRNET_SAVE_DIR', os.path.join(ROOT, 'processed_v2'))
else:
    DATA_DIR = os.environ.get('AMRNET_SAVE_DIR', './amrnet_data/processed')
LOOKUP_CSV = os.path.join(DATA_DIR, 'card_aro_lookup.csv')
OUTPUT_CSV = os.path.join(DATA_DIR, 'card_tolerance_sweep_results.csv')
OUTPUT_NULL_CSV = os.path.join(DATA_DIR, 'card_tolerance_sweep_permutation.csv')

PAIRS = [
    ('Escherichia_coli', 'Ciprofloxacin'),
    ('Klebsiella_pneumoniae', 'Ceftriaxone'),
    ('Staphylococcus_aureus', 'Oxacillin')
]
COHORT_COL = {
    'Staphylococcus_aureus_Oxacillin': 'S. aureus Salient Genes',
    'Escherichia_coli_Ciprofloxacin': 'E. coli Salient Genes',
    'Klebsiella_pneumoniae_Ceftriaxone': 'K. pneumoniae Salient Genes',
}
TOLERANCES = [1.0, 3.0, 5.0, 15.0]


# --- 1. AMRNet Architecture ---
class AMRNet(nn.Module):
    def __init__(self, input_dim=6000, hidden_dims=(1024, 256, 64), dropout=0.3):
        super().__init__()
        # Dense, input-dependent gate (Linear 6000x6000 + sigmoid). Each gate value
        # depends on the whole spectrum, so it is NOT a fixed per-bin importance
        # coefficient; treat gate-based saliency as exploratory.
        self.attention = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.Sigmoid()
        )
        layers, prev_dim = [], input_dim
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

    def forward(self, x):
        attn_weights = self.attention(x)
        return self.classifier(self.backbone(x * attn_weights)).squeeze(-1)


# --- 2. Load and validate the CARD reference lookup ---
card_df = pd.read_csv(LOOKUP_CSV)
print(f"Loaded CARD lookup table with {len(card_df)} reference mappings.")
print(f"Columns present: {list(card_df.columns)}")
for col in ('bin_index', 'mass_diff_da', 'gene', 'species'):
    if col not in card_df.columns:
        raise KeyError(f"Lookup table is missing required column '{col}'.")
assert card_df['bin_index'].notna().all(), "NaN in bin_index"
assert card_df['bin_index'].between(0, N_BINS - 1).all(), "bin_index outside [0, N_BINS-1]"
assert card_df['mass_diff_da'].notna().all(), "NaN in mass_diff_da"
assert (card_df['mass_diff_da'] >= 0).all(), \
    "Negative mass_diff_da: the column must be an ABSOLUTE difference (or apply .abs() once)."
assert card_df['gene'].notna().all(), "NaN in gene"
assert card_df['species'].notna().all(), "NaN in species"
card_df['bin_index'] = card_df['bin_index'].astype(int)
card_df['gene'] = card_df['gene'].astype(str)
card_df['species'] = card_df['species'].astype(str).str.strip()
for sp, _ in PAIRS:
    n_sp = (card_df['species'] == sp.replace('_', ' ')).sum()
    print(f"  {sp.replace('_', ' ')}: {n_sp} lookup rows")
    if n_sp == 0:
        print(f"  WARNING: no lookup rows for '{sp.replace('_', ' ')}'; check species naming.")


# --- 3. Salient attention bins (two definitions) ---
def mean_gate(model, X, batch_size=32):
    """Mean sigmoid-gate value per bin, computed batch-wise."""
    model.eval()
    gate_sum = np.zeros(X.shape[1], dtype=np.float64)
    n = 0
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            xb = torch.tensor(X[start:start + batch_size], dtype=torch.float32, device=DEVICE)
            gate_sum += model.attention(xb).sum(dim=0).cpu().numpy()
            n += len(xb)
    return gate_sum / max(n, 1)

def top_k_bins(score, k):
    return np.sort(np.argsort(-score)[:k])

salient = {}   # (tag, definition) -> sorted np.ndarray of bin indices

print("\nExtracting salient attention bins...")
for sp, ab in PAIRS:
    tag = f"{sp}_{ab}"
    npz_file = os.path.join(DATA_DIR, f"{tag}.npz")
    model_file = os.path.join(DATA_DIR, f"{tag}_model.pt")

    if not (os.path.exists(npz_file) and os.path.exists(model_file)):
        print(f"Skipping {tag}: model or data missing.")
        continue

    with np.load(npz_file) as data:
        X_te, y_te = data['X_test'], data['y_test']

    res_mask = (y_te == 1)
    sus_mask = (y_te == 0)
    if res_mask.sum() == 0:
        continue

    model = AMRNet(input_dim=X_te.shape[1]).to(DEVICE)
    model.load_state_dict(torch.load(model_file, map_location=DEVICE, weights_only=True))
    model.eval()

    attn_res = mean_gate(model, X_te[res_mask])
    salient[(tag, 'R_mean')] = top_k_bins(attn_res, K_TOP)
    if sus_mask.sum() > 0:
        attn_sus = mean_gate(model, X_te[sus_mask])
        salient[(tag, 'R_minus_S')] = top_k_bins(attn_res - attn_sus, K_TOP)
    print(f"  [{sp} / {ab}] extracted top-{K_TOP} bins "
          f"(R n={int(res_mask.sum())}, S n={int(sus_mask.sum())})")


# --- 4. Incidence matrices, null models, FDR ---
rng = np.random.default_rng(SEED)

def build_incidence(sub):
    """bins x genes boolean matrix for the (species, tolerance)-filtered table."""
    genes = sub['gene'].unique()
    gid = {g: i for i, g in enumerate(genes)}
    M = np.zeros((N_BINS, len(genes)), dtype=bool)
    if len(sub):
        M[sub['bin_index'].values, sub['gene'].map(gid).values] = True
    return M, list(genes)

def hits(M, idx_chunk):
    """Distinct genes hit by each row of bin indices (c, k) -> (c,)."""
    return M[idx_chunk].any(axis=1).sum(axis=1)

def random_subset_idx(c, size, k):
    """c random k-subsets (without replacement) of range(size) -> (c, k).
    kth = k-1 is the explicit boundary and stays valid even when k == size."""
    rand = rng.random((c, size), dtype=np.float32)
    return np.argpartition(rand, k - 1, axis=1)[:, :k]

def null_uniform(M, sal_idx, n_perm, chunk=1000):
    k = len(sal_idx)
    out = []
    for s in range(0, n_perm, chunk):
        c = min(chunk, n_perm - s)
        out.append(hits(M, random_subset_idx(c, N_BINS, k)))
    return np.concatenate(out)

def null_region_matched(M, sal_idx, n_perm, chunk=1000):
    """Keep the number of salient bins in each broad m/z region; resample the
    positions uniformly within each region."""
    region_of = sal_idx // REGION_WIDTH_BINS
    counts = np.bincount(region_of, minlength=N_REGIONS)
    out = []
    for s in range(0, n_perm, chunk):
        c = min(chunk, n_perm - s)
        parts = []
        for r in np.nonzero(counts)[0]:
            start = r * REGION_WIDTH_BINS
            size = min(REGION_WIDTH_BINS, N_BINS - start)
            parts.append(random_subset_idx(c, size, int(counts[r])) + start)
        out.append(hits(M, np.concatenate(parts, axis=1)))
    return np.concatenate(out)

def null_cluster_shift(M, sal_idx, n_perm, chunk=1000):
    """Circularly shift the whole salient set by a random offset, preserving its
    internal spacing/clustering."""
    out = []
    for s in range(0, n_perm, chunk):
        c = min(chunk, n_perm - s)
        offsets = rng.integers(0, N_BINS, size=c)
        idx = (sal_idx[None, :] + offsets[:, None]) % N_BINS
        out.append(hits(M, idx))
    return np.concatenate(out)

NULL_MODELS = {
    'uniform': null_uniform,
    'region_matched': null_region_matched,
    'cluster_shift': null_cluster_shift,
}

def bh_adjust(p):
    """Benjamini-Hochberg FDR-adjusted p-values (same order as input)."""
    p = np.asarray(p, dtype=float)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    adj_sorted = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty(n)
    adj[order] = np.clip(adj_sorted, 0, 1)
    return adj

sweep_rows, null_rows = [], []

for tol in TOLERANCES:
    tol_card = card_df[card_df['mass_diff_da'] <= tol]      # mass_diff_da is absolute

    wide = {
        'Tolerance Window': f"± {tol:.0f} Da",
        'Total CARD Matches': len(tol_card),
        'Unique Genes (Window)': tol_card['gene'].nunique(),
        'Bins Matched (Global)': tol_card['bin_index'].nunique(),
    }
    flags = {'qacJ Retained': False, 'dfrA9 Retained': False}

    for sp, ab in PAIRS:
        tag = f"{sp}_{ab}"
        species_name = sp.replace('_', ' ')
        sub = tol_card[tol_card['species'] == species_name]     # species-filtered
        M, genes = build_incidence(sub)

        for definition in ('R_mean', 'R_minus_S'):
            sal_idx = salient.get((tag, definition))
            if sal_idx is None:
                continue
            observed = int(M[sal_idx].any(axis=0).sum()) if M.shape[1] else 0

            for null_name, fn in NULL_MODELS.items():
                nulls = fn(M, sal_idx, N_PERM) if M.shape[1] else np.zeros(N_PERM, dtype=int)
                p_val = (1 + int((nulls >= observed).sum())) / (1 + N_PERM)
                null_rows.append({
                    'Null model': null_name,
                    'Cohort': tag, 'Saliency': definition,
                    'Tolerance Window': f"± {tol:.0f} Da",
                    'K salient bins': len(sal_idx),
                    'Species-filtered genes in window': len(genes),
                    'Observed matched genes': observed,
                    'Null mean': float(nulls.mean()),
                    'Null 95th pct': float(np.percentile(nulls, 95)),
                    'Empirical p (raw)': p_val,
                })

            if definition == 'R_mean':
                wide[COHORT_COL[tag]] = observed
                hit_mask = M[sal_idx].any(axis=0) if M.shape[1] else np.array([], dtype=bool)
                hit_genes = [g.lower() for g, h in zip(genes, hit_mask) if h]
                if sp == 'Staphylococcus_aureus' and any('qacj' in g for g in hit_genes):
                    flags['qacJ Retained'] = True
                if sp == 'Escherichia_coli' and any('dfra9' in g for g in hit_genes):
                    flags['dfrA9 Retained'] = True

    wide['qacJ Retained'] = 'Yes' if flags['qacJ Retained'] else 'No'
    wide['dfrA9 Retained'] = 'Yes' if flags['dfrA9 Retained'] else 'No'
    sweep_rows.append(wide)


# --- 5. FDR correction (within each null model, across all tests) & output ---
df_sweep = pd.DataFrame(sweep_rows)
df_null = pd.DataFrame(null_rows)

if len(df_null):
    df_null['Empirical p (BH-FDR)'] = np.nan
    for null_name in NULL_MODELS:
        m = (df_null['Null model'] == null_name).values
        df_null.loc[m, 'Empirical p (BH-FDR)'] = bh_adjust(df_null.loc[m, 'Empirical p (raw)'].values)

df_sweep.to_csv(OUTPUT_CSV, index=False)
df_null.to_csv(OUTPUT_NULL_CSV, index=False)

print("\n" + "=" * 80)
print("TABLE IV: MASS-TOLERANCE SENSITIVITY SWEEP (species-filtered, resistant-mean saliency)")
print("=" * 80)
print(df_sweep.to_string(index=False))

if len(df_null):
    n_tests = int((df_null['Null model'] == 'uniform').sum())
    print("\n" + "=" * 80)
    print(f"PERMUTATION NULLS ({N_PERM} permutations per row; BH-FDR over {n_tests} tests per null model)")
    print("=" * 80)
    show = ['Null model', 'Cohort', 'Saliency', 'Tolerance Window', 'Observed matched genes',
            'Null mean', 'Null 95th pct', 'Empirical p (raw)', 'Empirical p (BH-FDR)']
    print(df_null[show].to_string(index=False))
print("=" * 80)
print("Interpretation: 'uniform' is the primary baseline; 'region_matched' and 'cluster_shift' "
      "are sensitivity analyses. A match count supports grounding only if it clearly exceeds "
      "ALL of them after FDR correction. Gate-based saliency is exploratory and does not "
      "identify causal bins or specific resistance proteins. The tolerance windows are nested, "
      "so the tests are positively dependent (BH remains valid under positive dependence).")
print(f"Results saved to: {OUTPUT_CSV}\nNull table saved to: {OUTPUT_NULL_CSV}\n")
