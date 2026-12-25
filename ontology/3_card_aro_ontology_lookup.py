# =============================================================================
# 3_card_aro_ontology_lookup.py (corrected)
# Constructs the ARO/CARD ontology lookup table (card_aro_lookup.csv) read by
# card_mass_tolerance_sweep.py and colab_ontology_interpretability.py.
#
# WHAT THIS DOES
#   CARD links gene/protein sequences to ARO ontology terms but contains NO
#   mass-spectrometry data. To connect a resistance protein to a bin of the
#   binned_6000 MALDI-TOF spectrum we:
#     1) filter CARD protein sequences to the 3 target species,
#     2) compute each protein's theoretical average mass from its sequence,
#     3) convert it to the singly-protonated m/z ([M+H]+; optionally [M+2H]2+),
#     4) match that m/z to every bin within +/- MZ_TOLERANCE_DA,
#     5) attach ARO term / drug class / mechanism to each candidate bin.
#
# Fixes vs. the previous version:
#   1. google.colab is imported inside try/except; input/output paths can be
#      set with environment variables (the Drive-wide os.walk is only a
#      fallback).
#   2. SPECIES MATCHING: CARD species strings are often strain/subspecies
#      level ("Escherichia coli str. K-12 substr. MG1655", "Staphylococcus
#      aureus subsp. aureus NCTC 8325"). The old exact match silently dropped
#      them. Strings that start with a target species followed by a space are
#      now accepted and mapped to the canonical species name, so downstream
#      `species == 'Escherichia coli'` filters keep working.
#   3. HEADER PARSING is field-based and reports how many records could not be
#      parsed instead of dropping them silently.
#   4. Sequences containing non-standard residues (X, B, Z, U, ...) used to be
#      given a too-low mass (unknown residues counted as 0 Da); they are now
#      excluded and counted. A trailing '*' stop symbol is stripped.
#   5. The proton mass is added ([M+H]+ m/z, not the neutral mass). An optional
#      doubly-charged series ([M+2H]2+, AMRNET_INCLUDE_2PLUS=1) is available;
#      the 'charge_state' column records which one produced a match.
#   6. aro_index metadata is de-duplicated per ARO accession (a repeated ARO
#      row used to duplicate matches), required columns are checked, and
#      identical records (same gene, species, ARO accession, mass) are
#      de-duplicated so "total matches" are not inflated by repeated entries.
#   7. Duplicate MZ_RANGE definitions removed; stale internal comments removed.
#
# HONEST LIMITATIONS
#   * This is a theoretical-mass proxy, NOT a validated biomarker mapping.
#   * Real peaks shift (PTMs, N-terminal Met removal, signal-peptide cleavage,
#     calibration drift); none of these are modelled, and peak width (~10-20 Da
#     at 10 kDa) is a resolution effect, not a mass-accuracy guarantee.
#   * Standard biotyping spectra (2-20 kDa) mostly show abundant ribosomal /
#     housekeeping proteins; most resistance proteins are heavier and will
#     correctly get no match.
#   * With 3 Da bins, +/-15 Da spans up to 11 bins per protein; a match is a
#     hypothesis to validate against the literature, not an identification.
#   * Several proteins can fall in the same bin; ALL candidates are kept.
#
# The lookup is built at the loosest tolerance (MZ_TOLERANCE_DA = 15). The
# downstream scripts can narrow it via the 'mass_diff_da' column
# (absolute m/z difference between the theoretical m/z and the bin value).
# =============================================================================

import os
import re
import numpy as np
import pandas as pd

try:
    from google.colab import drive
    drive.mount('/content/drive')
except ImportError:
    pass

IN_COLAB = os.path.exists('/content/drive/MyDrive')
ROOT = os.environ.get('AMRNET_ROOT', '/content/drive/MyDrive/TL-MALDI-AMR')   # project folder on Drive


# --- Locate inputs ----------------------------------------------------------
def find_file(roots, name):
    for root in roots:
        if not root or not os.path.isdir(root):
            continue
        for dirpath, _, filenames in os.walk(root):
            if name in filenames:
                return os.path.join(dirpath, name)
    return None

SEARCH_ROOTS = [os.environ.get('AMRNET_CARD_DIR'),
                ROOT if IN_COLAB else None, os.path.join(ROOT, 'data') if IN_COLAB else None,
                '.', './Datasets',
                '/content/drive/MyDrive' if IN_COLAB else None]

FASTA_PATH = os.environ.get('AMRNET_CARD_FASTA') or \
    find_file(SEARCH_ROOTS, 'protein_fasta_protein_homolog_model.fasta')
ARO_INDEX_PATH = os.environ.get('AMRNET_ARO_INDEX') or \
    find_file(SEARCH_ROOTS, 'aro_index.tsv')
if FASTA_PATH is None or ARO_INDEX_PATH is None:
    raise FileNotFoundError(
        "Could not find protein_fasta_protein_homolog_model.fasta and/or aro_index.tsv. "
        "Extract them from the CARD download (card.mcmaster.ca/download), or set "
        "AMRNET_CARD_FASTA / AMRNET_ARO_INDEX / AMRNET_CARD_DIR."
    )
print(f"Using FASTA: {FASTA_PATH}\nUsing ARO index: {ARO_INDEX_PATH}")

if IN_COLAB:
    SAVE_DIR = os.environ.get('AMRNET_SAVE_DIR', os.path.join(ROOT, 'processed_v2'))
else:
    SAVE_DIR = os.environ.get('AMRNET_SAVE_DIR', './amrnet_data/processed')
OUTPUT_PATH = os.path.join(SAVE_DIR, 'card_aro_lookup.csv')

TARGET_SPECIES = ['Escherichia coli', 'Klebsiella pneumoniae', 'Staphylococcus aureus']

MZ_RANGE_MIN, MZ_RANGE_MAX = 2000, 20000
N_BINS = 6000
BIN_WIDTH_DA = 3.0
MZ_TOLERANCE_DA = 15          # loosest tolerance built into the table (+/- Da)
PROTON_MASS = 1.00728         # Da
INCLUDE_DOUBLY_CHARGED = os.environ.get('AMRNET_INCLUDE_2PLUS', '0') == '1'
CHARGE_STATES = (1, 2) if INCLUDE_DOUBLY_CHARGED else (1,)


# %% Step 1 — Average amino-acid residue masses (Da) and mass calculation
AA_MASS = {
    'G': 57.0519, 'A': 71.0788, 'S': 87.0782, 'P': 97.1167, 'V': 99.1326,
    'T': 101.1051, 'C': 103.1388, 'L': 113.1594, 'I': 113.1594, 'N': 114.1038,
    'D': 115.0886, 'Q': 128.1307, 'K': 128.1741, 'E': 129.1155, 'M': 131.1926,
    'H': 137.1411, 'F': 147.1766, 'R': 156.1875, 'Y': 163.1760, 'W': 186.2132,
}
WATER_MASS = 18.0153

def theoretical_mass(seq):
    """Neutral average mass, or None if the sequence has non-standard residues."""
    seq = re.sub(r'\s+', '', seq).upper().rstrip('*')
    if not seq or any(aa not in AA_MASS for aa in seq):
        return None
    return sum(AA_MASS[aa] for aa in seq) + WATER_MASS


# %% Step 2 — Parse CARD protein FASTA, filter to target species
def canonical_species(raw, targets=TARGET_SPECIES):
    """Map a CARD species string (possibly strain/subspecies level) to a target
    species, or None. Accepts 'X' and 'X <anything>' but not 'XY...'."""
    raw = raw.strip()
    for t in targets:
        if raw == t or raw.startswith(t + ' '):
            return t
    return None

def parse_header(header):
    """Field-based parse of '>gb|ACCESSION|[...|]ARO:XXXXXXX|Gene_Name [Species]'.
    Returns (accession, aro_accession, gene_name, raw_species) or None."""
    parts = header.lstrip('>').split('|')
    aro = next((p for p in parts if re.fullmatch(r'ARO:\d+', p)), None)
    if aro is None or len(parts) < 3:
        return None
    m = re.match(r'(.+?)\s*\[([^\[\]]+)\]\s*$', parts[-1])
    if not m:
        return None
    return parts[1], aro, m.group(1).strip(), m.group(2).strip()

def parse_card_fasta(fasta_path, targets):
    records = []
    stats = dict(total=0, unparsed=0, other_species=0, strict_species_match=0,
                 nonstandard_residues=0, kept=0)
    header, seq_lines = None, []

    def flush():
        if header is None:
            return
        stats['total'] += 1
        parsed = parse_header(header)
        if parsed is None:
            stats['unparsed'] += 1
            return
        accession, aro_acc, gene_name, raw_species = parsed
        species = canonical_species(raw_species, targets)
        if species is None:
            stats['other_species'] += 1
            return
        seq = ''.join(seq_lines)
        mass = theoretical_mass(seq)
        if mass is None:
            stats['nonstandard_residues'] += 1
            return
        if raw_species == species:
            stats['strict_species_match'] += 1
        stats['kept'] += 1
        records.append({
            'protein_accession': accession,
            'aro_accession': aro_acc,
            'gene_name': gene_name,
            'species': species,
            'raw_species': raw_species,
            'sequence_length': len(re.sub(r'\s+', '', seq).rstrip('*')),
            'theoretical_mass_da': mass,
        })

    with open(fasta_path) as f:
        for line in f:
            line = line.rstrip('\n')
            if line.startswith('>'):
                flush()
                header, seq_lines = line, []
            else:
                seq_lines.append(line)
        flush()  # last record

    return pd.DataFrame(records), stats

card_proteins, parse_stats = parse_card_fasta(FASTA_PATH, TARGET_SPECIES)
print(f"\nFASTA records: {parse_stats['total']} | unparsed headers: {parse_stats['unparsed']} | "
      f"other species: {parse_stats['other_species']} | "
      f"excluded (non-standard residues): {parse_stats['nonstandard_residues']} | "
      f"kept: {parse_stats['kept']}")
print(f"  of the kept records, {parse_stats['strict_species_match']} had an exact species string; "
      f"{parse_stats['kept'] - parse_stats['strict_species_match']} were strain/subspecies-level "
      f"(missed by the old exact match).")
if parse_stats['unparsed'] > 0.05 * max(parse_stats['total'], 1):
    print("  WARNING: >5% of headers could not be parsed; check the FASTA header format.")
if card_proteins.empty:
    raise RuntimeError("No CARD protein records matched the target species.")
print(card_proteins['species'].value_counts())


# %% Step 3 — Merge in ARO ontology metadata (drug class, mechanism, gene family)
aro_index = pd.read_csv(ARO_INDEX_PATH, sep='\t')
needed = ['ARO Accession', 'ARO Name', 'AMR Gene Family',
          'Drug Class', 'Resistance Mechanism', 'CARD Short Name']
missing_cols = [c for c in needed if c not in aro_index.columns]
if missing_cols:
    raise KeyError(f"aro_index.tsv is missing expected columns: {missing_cols}")

# One row per ARO accession (repeated rows would duplicate every match).
aro_meta = aro_index[needed].drop_duplicates(subset='ARO Accession', keep='first')

n_before = len(card_proteins)
card_proteins = card_proteins.merge(
    aro_meta, left_on='aro_accession', right_on='ARO Accession', how='left'
)
assert len(card_proteins) == n_before, "ARO merge changed the number of protein records."

# De-duplicate identical records (same gene, species, ARO accession, mass).
card_proteins['_mass_key'] = card_proteins['theoretical_mass_da'].round(2)
n_before = len(card_proteins)
card_proteins = card_proteins.drop_duplicates(
    subset=['gene_name', 'species', 'aro_accession', '_mass_key']
).drop(columns='_mass_key').reset_index(drop=True)
print(f"After ARO merge and de-duplication: {len(card_proteins)} records "
      f"({n_before - len(card_proteins)} duplicates removed)")


# %% Step 4 — Reconstruct the m/z axis
# The binned_6000 files store only "bin_index  binned_intensity"; the m/z axis is
# reconstructed from the binning scheme (6000 bins, 3 Da, 2000-20000 Da). Whether
# the axis value is a bin's left edge or centre is a <= 1.5 Da question, which is
# small relative to the +/-15 Da tolerance.
mz_axis = MZ_RANGE_MIN + np.arange(N_BINS, dtype=np.float64) * BIN_WIDTH_DA
print(f"\nReconstructed m/z axis: {mz_axis.min():.1f} - {mz_axis.max():.1f}, "
      f"{len(mz_axis)} bins ({BIN_WIDTH_DA:.0f} Da width)")
print(f"Charge states considered: {CHARGE_STATES}")


# %% Step 5 — Match each protein's theoretical m/z to bins within tolerance
lookup_rows = []
n_in_range = 0
for _, row in card_proteins.iterrows():
    in_range_any = False
    for z in CHARGE_STATES:
        theo_mz = (row['theoretical_mass_da'] + z * PROTON_MASS) / z
        if not (MZ_RANGE_MIN <= theo_mz <= MZ_RANGE_MAX):
            continue
        in_range_any = True
        diffs = np.abs(mz_axis - theo_mz)
        for bin_idx in np.where(diffs <= MZ_TOLERANCE_DA)[0]:
            lookup_rows.append({
                'bin_index': int(bin_idx),
                'mz_value': float(mz_axis[bin_idx]),
                'mass_diff_da': float(diffs[bin_idx]),      # absolute m/z difference
                'charge_state': int(z),
                'theoretical_mz': float(theo_mz),
                'theoretical_mass_da': float(row['theoretical_mass_da']),
                'gene': row['gene_name'],
                'species': row['species'],
                'raw_species': row['raw_species'],
                'aro_accession': row['aro_accession'],
                'aro_term': row['ARO Name'],
                'gene_family': row['AMR Gene Family'],
                'drug_class': row['Drug Class'],
                'resistance_mechanism': row['Resistance Mechanism'],
                'card_short_name': row['CARD Short Name'],
            })
    n_in_range += int(in_range_any)

print(f"\n{n_in_range} / {len(card_proteins)} CARD proteins have an [M+H]+"
      f"{'/[M+2H]2+' if INCLUDE_DOUBLY_CHARGED else ''} m/z inside "
      f"{MZ_RANGE_MIN}-{MZ_RANGE_MAX}. A small fraction is expected: most resistance "
      f"proteins (e.g. many beta-lactamases) are heavier than the biotyping range.")

if not lookup_rows:
    raise RuntimeError("No CARD protein fell within tolerance of any bin; nothing to write.")

card_aro_lookup = pd.DataFrame(lookup_rows).sort_values(['bin_index', 'mass_diff_da'])
assert card_aro_lookup['bin_index'].between(0, N_BINS - 1).all()
assert (card_aro_lookup['mass_diff_da'] >= 0).all()
print(f"Built lookup table: {len(card_aro_lookup)} bin-to-ARO candidate matches, "
      f"covering {card_aro_lookup['bin_index'].nunique()} unique bins")

os.makedirs(os.path.dirname(os.path.abspath(OUTPUT_PATH)), exist_ok=True)
card_aro_lookup.to_csv(OUTPUT_PATH, index=False)
print(f"Saved to {OUTPUT_PATH}")


# %% Step 6 — Sanity-check the results
print("\n=== Sample matches per species ===")
for sp in TARGET_SPECIES:
    sp_matches = card_aro_lookup[card_aro_lookup['species'] == sp]
    print(f"\n{sp}: {len(sp_matches)} candidate matches, "
          f"{sp_matches['gene'].nunique()} unique genes, "
          f"{sp_matches['bin_index'].nunique()} unique bins")
    if len(sp_matches):
        print(sp_matches[['gene', 'mz_value', 'mass_diff_da', 'charge_state', 'drug_class']].head(5))

print("\n=== Next step ===")
print("Treat these matches as hypotheses: cross-check a handful against published "
      "MALDI-TOF AMR biomarker literature before using them as interpretability "
      "evidence, and assess them with the permutation tests in "
      "card_mass_tolerance_sweep.py. Narrowing the tolerance (mass_diff_da) or "
      "restricting to specific gene families are the levers if matches do not hold up. "
      "Note: counts differ from earlier versions (species handling, proton mass, "
      "de-duplication), so downstream tables must be regenerated.")
