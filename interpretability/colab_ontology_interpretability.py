# =============================================================================
# AMRNet — ARO/CARD Ontology Interpretability (corrected)
#
# Run AFTER:
#   1) corrected train_amrnet_driams_a.py (needs the saved *_model.pt and *.npz
#      files in the processed directory), and
#   2) 3_card_aro_ontology_lookup.py (creates card_aro_lookup.csv, the
#      bin-to-gene table this script reads).
#
# Fixes vs. the previous version:
#   1. google.colab is imported inside try/except (the script used to crash
#      outside Colab); paths have local fallbacks / environment overrides.
#   2. torch.load(weights_only=True); samples are processed in batches instead
#      of one forward pass per sample.
#   3. A chance baseline is reported next to every observed hit rate: the exact
#      probability that K RANDOM bins would hit the same gene (hypergeometric),
#      and the probability of at least one hit of any gene.
#   4. A susceptible-isolate contrast is added. The old script looked at
#      correctly-predicted resistant samples only, so bins that are high for
#      EVERY isolate looked "resistance-related". Hit rates are now reported
#      for correctly-predicted R and S samples and their difference.
#   5. Optional tolerance filter on the lookup (AMRNET_TOL_DA, default: use
#      the table as built, i.e. whatever tolerance 3_card_aro_ontology_lookup.py
#      used) and per-gene output table.
#
# IMPORTANT INTERPRETATION NOTES
#   * The gate is a dense, input-dependent Linear(6000, 6000) + sigmoid; gate
#     values are an exploratory saliency, not a causal explanation.
#   * Samples of one cohort share one model, so their top-K bin sets are highly
#     correlated. Per-sample hit rates are therefore DESCRIPTIVE and no p-values
#     are computed here (a per-sample binomial/Fisher test would count the same
#     evidence many times). The formal, cohort-level test (permutation nulls +
#     FDR) is card_mass_tolerance_sweep.py.
#   * A mass match is not an identification of a protein.
# =============================================================================

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import hypergeom

try:
    from google.colab import drive
    drive.mount('/content/drive')
except ImportError:
    pass

N_BINS = 6000
TOP_K = 20
BATCH_SIZE = 64

ROOT = os.environ.get('AMRNET_ROOT', '/content/drive/MyDrive/TL-MALDI-AMR')   # project folder on Drive
if os.path.exists('/content/drive/MyDrive'):
    SAVE_DIR = os.environ.get('AMRNET_SAVE_DIR', os.path.join(ROOT, 'processed_v2'))
else:
    SAVE_DIR = os.environ.get('AMRNET_SAVE_DIR', './amrnet_data/processed')
TOLERANCE_DA = float(os.environ.get('AMRNET_TOL_DA', 'inf'))   # inf = use table as built

TARGET_SPECIES = ['Escherichia coli', 'Klebsiella pneumoniae', 'Staphylococcus aureus']
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# %% Step 1 — Load and validate the CARD/ARO lookup table
LOOKUP_PATH = os.path.join(SAVE_DIR, 'card_aro_lookup.csv')
if not os.path.exists(LOOKUP_PATH):
    raise FileNotFoundError(
        f"{LOOKUP_PATH} not found. Run 3_card_aro_ontology_lookup.py first."
    )
card_aro_lookup = pd.read_csv(LOOKUP_PATH)
for col in ('bin_index', 'gene', 'species', 'mass_diff_da'):
    if col not in card_aro_lookup.columns:
        raise KeyError(f"Lookup table is missing required column '{col}'.")
assert card_aro_lookup['bin_index'].between(0, N_BINS - 1).all(), "bin_index outside [0, 5999]"
card_aro_lookup['bin_index'] = card_aro_lookup['bin_index'].astype(int)
card_aro_lookup['gene'] = card_aro_lookup['gene'].astype(str)
card_aro_lookup['species'] = card_aro_lookup['species'].astype(str).str.strip()
if np.isfinite(TOLERANCE_DA):
    card_aro_lookup = card_aro_lookup[card_aro_lookup['mass_diff_da'] <= TOLERANCE_DA]
    print(f"Using only lookup rows with mass_diff_da <= {TOLERANCE_DA} Da")
print(f"Loaded CARD/ARO lookup: {len(card_aro_lookup)} candidate bin matches")
for sp in TARGET_SPECIES:
    sp_matches = card_aro_lookup[card_aro_lookup['species'] == sp]
    print(f"  {sp}: {len(sp_matches)} matches, {sp_matches['gene'].nunique()} unique genes")


# %% Step 2 — Model architecture (must match training exactly)
class AMRNet(nn.Module):
    def __init__(self, input_dim=6000, hidden_dims=(1024, 256, 64), dropout=0.3):
        super().__init__()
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


# %% Step 3 — Batched extraction of top-K attention bins and probabilities
def top_attention_bins_batch(model, X, top_k=TOP_K, batch_size=BATCH_SIZE):
    """Returns (top_idx [n, top_k], probs [n]) for every row of X."""
    model.eval()
    tops, probs = [], []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            xb = torch.tensor(X[start:start + batch_size], dtype=torch.float32, device=DEVICE)
            logits, attn = model(xb, return_attention=True)
            probs.append(torch.sigmoid(logits).cpu().numpy())
            tops.append(torch.topk(attn, top_k, dim=1).indices.cpu().numpy())
    return np.concatenate(tops, axis=0), np.concatenate(probs, axis=0)


# %% Step 4 — Hit counting and chance baselines
def build_incidence(species_lookup):
    """bins x genes boolean matrix for one species' (tolerance-filtered) lookup."""
    genes = species_lookup['gene'].unique()
    gid = {g: i for i, g in enumerate(genes)}
    M = np.zeros((N_BINS, len(genes)), dtype=bool)
    if len(species_lookup):
        M[species_lookup['bin_index'].values, species_lookup['gene'].map(gid).values] = True
    return M, list(genes)

def gene_hits(M, top_idx):
    """Boolean (n_samples, n_genes): does the sample's top-K set hit the gene?"""
    if M.shape[1] == 0:
        return np.zeros((len(top_idx), 0), dtype=bool)
    return M[top_idx].any(axis=1)

def chance_hit_prob(n_matched_bins, k=TOP_K, n_bins=N_BINS):
    """P(a uniformly random k-subset of bins contains at least one of the
    n_matched_bins), exact (hypergeometric)."""
    n_matched_bins = np.asarray(n_matched_bins)
    return 1.0 - hypergeom.pmf(0, n_bins, n_matched_bins, k)


SPECIES_ANTIBIOTICS = {
    'Escherichia coli': 'Ciprofloxacin',
    'Klebsiella pneumoniae': 'Ceftriaxone',
    'Staphylococcus aureus': 'Oxacillin',
}

all_explanations = []
gene_rows = []

for species, ab in SPECIES_ANTIBIOTICS.items():
    tag = f"{species.replace(' ', '_')}_{ab}"
    model_path = os.path.join(SAVE_DIR, f'{tag}_model.pt')
    npz_path = os.path.join(SAVE_DIR, f'{tag}.npz')

    if not (os.path.exists(model_path) and os.path.exists(npz_path)):
        print(f"Missing files for {tag}, skipping.")
        continue

    model = AMRNet(input_dim=N_BINS).to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE, weights_only=True))
    with np.load(npz_path) as data:
        X_test, y_test = data['X_test'], data['y_test']

    species_lookup = card_aro_lookup[card_aro_lookup['species'] == species]
    M, genes = build_incidence(species_lookup)

    top_idx, probs = top_attention_bins_batch(model, X_test)

    # Correctly predicted isolates of each class (threshold 0.5)
    r_mask = (y_test == 1) & (probs >= 0.5)
    s_mask = (y_test == 0) & (probs < 0.5)
    n_r, n_s = int(r_mask.sum()), int(s_mask.sum())

    hits_r = gene_hits(M, top_idx[r_mask])
    hits_s = gene_hits(M, top_idx[s_mask])

    # Chance baselines for K random bins
    bins_per_gene = M.sum(axis=0) if M.shape[1] else np.array([], dtype=int)
    chance_gene = chance_hit_prob(bins_per_gene) if M.shape[1] else np.array([])
    n_matched_bins = int(M.any(axis=1).sum()) if M.shape[1] else 0
    chance_any = float(chance_hit_prob(n_matched_bins))

    any_r = float(hits_r.any(axis=1).mean()) if n_r else float('nan')
    any_s = float(hits_s.any(axis=1).mean()) if n_s else float('nan')

    print(f"\n=== {species} / {ab} ===")
    print(f"Correctly-predicted isolates: R = {n_r}, S = {n_s} "
          f"(lookup: {len(genes)} genes, {n_matched_bins} matched bins)")
    print(f"At least one ARO/CARD match in the top-{TOP_K} bins:  "
          f"R {100*any_r:.1f}% | S {100*any_s:.1f}% | chance (random {TOP_K} bins) {100*chance_any:.1f}%")
    print("(Descriptive only: isolates share one model, so they are not independent; "
          "no p-values here. See card_mass_tolerance_sweep.py for the permutation test.)")

    per_gene = []
    for j, g in enumerate(genes):
        r_rate = float(hits_r[:, j].mean()) if n_r else float('nan')
        s_rate = float(hits_s[:, j].mean()) if n_s else float('nan')
        per_gene.append({
            'species': species, 'antibiotic': ab, 'gene': g,
            'bins_in_lookup': int(bins_per_gene[j]),
            'hit_rate_R': r_rate, 'hit_rate_S': s_rate,
            'R_minus_S': r_rate - s_rate if n_r and n_s else float('nan'),
            'chance_rate': float(chance_gene[j]),
            'fold_vs_chance_R': r_rate / chance_gene[j] if n_r and chance_gene[j] > 0 else float('nan'),
        })
    per_gene.sort(key=lambda d: -(d['hit_rate_R'] if d['hit_rate_R'] == d['hit_rate_R'] else -1))
    gene_rows.extend(per_gene)

    shown = [d for d in per_gene if d['hit_rate_R'] > 0][:10]
    if shown:
        print("Top genes by hit rate in R isolates (R | S | chance | fold vs chance):")
        for d in shown:
            print(f"  {d['gene']}: {100*d['hit_rate_R']:.1f}% | {100*d['hit_rate_S']:.1f}% | "
                  f"{100*d['chance_rate']:.1f}% | {d['fold_vs_chance_R']:.2f}x")
    else:
        print("No genes matched any high-attention bins for resistant isolates in this pair.")

    all_explanations.append({
        'species': species, 'antibiotic': ab,
        'n_resistant_correct': n_r, 'n_susceptible_correct': n_s,
        'any_match_rate_R': any_r, 'any_match_rate_S': any_s,
        'any_match_chance': chance_any,
        'top_genes_R': '; '.join(f"{d['gene']} ({100*d['hit_rate_R']:.1f}%)" for d in shown[:5]),
    })

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

explanations_df = pd.DataFrame(all_explanations)
summary_path = os.path.join(SAVE_DIR, 'ontology_interpretability_summary.csv')
explanations_df.to_csv(summary_path, index=False)
genes_path = os.path.join(SAVE_DIR, 'ontology_interpretability_per_gene.csv')
pd.DataFrame(gene_rows).to_csv(genes_path, index=False)
print(f"\nSaved summary to {summary_path}")
print(f"Saved per-gene table to {genes_path}")
