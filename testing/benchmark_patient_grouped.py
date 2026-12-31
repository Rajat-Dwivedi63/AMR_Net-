"""
benchmark_patient_grouped.py
============================

THE PROBLEM THIS SCRIPT FIXES
-----------------------------
Imagine a teacher who wants to know if students really learned the material.
She splits 100 practice questions into 70 for studying and 30 for the exam.
But she splits them at random - and some of the exam questions are the SAME
questions, just reworded. The students score brilliantly. They memorised,
they did not learn.

That is exactly what happened in this paper.

One patient often gives several samples to the lab. Those samples usually
hold the same bacterial strain, so their spectra look nearly identical.
And about HALF of all records share a patient with another record:

    E. coli         4,891 records from 2,406 patients   50.8% repeats
    K. pneumoniae   2,848 records from 1,418 patients   50.2% repeats
    S. aureus       3,791 records from 1,842 patients   51.4% repeats

The paper split at random. So for about half the test set, the model had
already seen that same patient while training. It could score well by
recognising the patient instead of detecting resistance.


WHAT THIS SCRIPT DOES INSTEAD
-----------------------------
It splits by PATIENT, not by record. Every sample from one person goes to
one side of the split and stays there. Nobody is on both sides.

Then it reports the two sets of scores next to each other.

EXPECT THE NEW NUMBERS TO BE LOWER. That is not a bug - it is the finding.
The lower numbers are the honest ones.


WHAT IS KEPT EXACTLY THE SAME
-----------------------------
The models, the training loop, the sampler, the scoring, and the statistics
are all IMPORTED from benchmark_multiseed.py, not copied. Copying would let
the two scripts quietly drift apart over time, and then the comparison would
be meaningless. Only ONE thing differs between the two scripts: the split.

Model sizes are checked against the paper before anything trains.


ONE MORE FIX INCLUDED
---------------------
The cut-off for "resistant" is chosen on the validation records and then
applied unchanged to the test records, instead of being stuck at 0.5. The
test records are never used to choose anything.


WHAT IT NEEDS (all made by train_amrnet_driams_a.py)
----------------------------------------------------
  processed/X_spectra.npy       the spectra
  processed/spectra_codes.npy   which row is which sample
  processed/meta_matched.csv    species, results and patient_no per sample


WHAT IT WRITES OUT -> processed/grouped/
----------------------------------------
  grouped_per_seed.csv            every model, task and seed
  grouped_summary.csv             averages, with the old numbers beside them
  grouped_delong_per_seed.csv     the statistical tests
  grouped_thresholds.csv          0.5 vs the validation-chosen cut-off
  <task>_grouped_predictions_seed<seed>.csv


HOW TO RUN IT
-------------
    python -u testing/benchmark_patient_grouped.py

About 1 to 2 hours on a laptop GPU for the default 5 seeds - the same work
as benchmark_multiseed.py. For a quicker look, use fewer seeds:

    PowerShell:  $env:AMRNET_BENCH_SEEDS=2
    Linux/Mac:   AMRNET_BENCH_SEEDS=2 python -u ...
"""

import os
import re
import sys
import glob
import time

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, roc_auc_score


# =============================================================================
# PART 1 - BORROW EVERYTHING FROM THE MAIN BENCHMARK
#
# We IMPORT the models and statistics instead of copying them. If someone
# changes a model in benchmark_multiseed.py, this script picks the change up
# automatically, so the two can never disagree about what "AMRNet" means.
#
# benchmark_multiseed.py only runs its experiment when you type
# `python benchmark_multiseed.py` directly (that is what its `if __name__ ==
# '__main__'` line is for), so importing it here starts nothing.
# =============================================================================

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)      # let Python find the file next to this one

try:
    import benchmark_multiseed as BM
except ImportError as exc:
    raise SystemExit(
        f"Could not import benchmark_multiseed.py from {HERE}.\n"
        f"Both scripts must sit in the same folder (testing/).\n"
        f"Original error: {exc}")

# Short local names for the borrowed pieces.
MSDeepAMR = BM.MSDeepAMR                      # the CNN we compare against
AMRNet = BM.AMRNet                            # our model
train_neural_model = BM.train_neural_model    # the training loop
predict_proba_nn = BM.predict_proba_nn        # asks a trained model for scores
calculate_metrics = BM.calculate_metrics      # AUROC, AP, F1, accuracy...
paired_delong_test = BM.paired_delong_test    # "is this gap real?"
holm_adjust = BM.holm_adjust                  # corrects for many tests at once
set_seed = BM.set_seed                        # makes runs repeatable
count_parameters = BM.count_parameters        # counts numbers inside a model
DEVICE = BM.DEVICE                            # the GPU, or the CPU
SEEDS = BM.SEEDS                              # the five random starting points
EXPECTED_PARAMS = BM.EXPECTED_PARAMS          # the sizes the paper reports

DATA_DIR = BM.DATA_DIR
OUT_DIR = os.environ.get('AMRNET_GROUPED_DIR') or os.path.join(DATA_DIR, 'grouped')

# The old random-split results, so we can print both side by side.
RANDOM_SPLIT_SUMMARY = os.path.join(
    BM.REPO, 'benchmark_results_v3', 'multiseed', 'benchmark_multiseed_summary.csv')

# One fixed split, shared by all models and all seeds, so the only thing that
# changes between runs is the model's own random starting point.
SPLIT_SEED = int(os.environ.get('AMRNET_GROUPED_SPLIT_SEED', '42'))
GROUP_COL = os.environ.get('AMRNET_GROUP_COL', 'patient_no')

TASKS = {'Escherichia coli': 'Ciprofloxacin',
         'Klebsiella pneumoniae': 'Ceftriaxone',
         'Staphylococcus aureus': 'Oxacillin'}
MODELS = ['RandomForest', 'MSDeepAMR_Adapted', 'AMRNet']


# =============================================================================
# PART 2 - READING THE LAB RESULTS
# =============================================================================

def parse_label(raw_value):
    """Turn a lab result into 1 (resistant), 0 (susceptible), or None (skip).

    The same rule as train_amrnet_driams_a.py, so the labels match exactly.

    The lab writes results in a few shapes:
      'R'        -> resistant                     -> 1
      'S'        -> susceptible                   -> 0
      'I'        -> intermediate, neither one     -> None (left out)
      '-' or NaN -> no result                     -> None
      'R(2)S(1)' -> tested 3 times: 2 R and 1 S   -> see below

    For a mixed result we take the cautious reading: if ANY test said
    resistant, call it resistant. In the clinic, missing resistance is the
    dangerous mistake.
    """
    if pd.isna(raw_value) or raw_value == '-':
        return None

    val = str(raw_value).strip()
    if val == 'R':
        return 1
    if val == 'S':
        return 0
    if val == 'I':
        return None

    # Pull the letters out of something like 'R(2)S(1)'
    tokens = re.findall(r'([RSI])\(\d+\)', val)
    if not tokens:
        return None
    if 'R' in tokens:
        return 1
    if 'S' in tokens:
        return 0
    return None


# =============================================================================
# PART 3 - THE SPLIT: ONE PATIENT, ONE SIDE
# =============================================================================

def grouped_split(y, groups, seed):
    """Split into train / validation / test, keeping each patient together.

    StratifiedGroupKFold does two jobs at once:
      - "Group": never breaks a patient apart across the split.
      - "Stratified": keeps roughly the same resistant/susceptible mix in
        every piece, so one piece doesn't end up with almost no resistant
        records and become impossible to score.

    Seven pieces gives about 71 / 14 / 14 percent, close to the 70 / 15 / 15
    the paper used, so the comparison stays fair.

    Then it CHECKS the guarantee rather than trusting it. If any patient
    turns up on two sides, it stops and refuses to print scores. A silently
    broken split that still prints nice numbers is the single worst thing
    that could happen here - the whole point of this script would be gone,
    and nobody would know.
    """
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed)

    # Each piece is a list of row positions. We don't need the spectra here,
    # only the labels and the patient numbers, so pass in a dummy X.
    folds = [te for _, te in sgkf.split(np.zeros(len(y)), y, groups)]

    test_idx, val_idx = folds[0], folds[1]
    train_idx = np.concatenate(folds[2:])      # the other five pieces

    # ---- the safety check this whole script exists for ----
    for a, b, na, nb in ((train_idx, test_idx, 'train', 'test'),
                         (train_idx, val_idx, 'train', 'val'),
                         (val_idx, test_idx, 'val', 'test')):
        shared = set(groups[a]) & set(groups[b])    # patients in BOTH pieces
        if shared:
            raise RuntimeError(
                f"{len(shared)} patients appear in both {na} and {nb}. "
                f"The grouped split failed; refusing to report leaked scores.")

    return np.sort(train_idx), np.sort(val_idx), np.sort(test_idx)


def pick_threshold(y_val, p_val):
    """Find the cut-off that gives the best F1 - on VALIDATION records only.

    Try 0.01, 0.02, ... 0.99 and keep whichever scores best. The test
    records are not touched, so this is not cheating: we pick the line on
    one set of records and then use it, unchanged, on another.
    """
    grid = np.round(np.arange(0.01, 1.00, 0.01), 2)
    scores = [f1_score(y_val, (p_val >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


# =============================================================================
# PART 4 - RUNNING IT
#
# main() is split into small named helpers so you can read it top to bottom.
# =============================================================================

def _print_header():
    """Say what we are about to do, so the log explains itself later."""
    print('=' * 74)
    print('PATIENT-GROUPED BENCHMARK')
    print('=' * 74)
    print(f'Device       : {DEVICE}')
    print(f'Data folder  : {DATA_DIR}')
    print(f'Output folder: {OUT_DIR}')
    print(f'Seeds        : {SEEDS}   (split seed {SPLIT_SEED}, fixed across models)')
    print(f'Grouping by  : {GROUP_COL}')
    print(f'Protocol     : {BM.EPOCHS} epochs, batch {BM.BATCH_SIZE}, '
          f'patience {BM.PATIENCE}  (imported from benchmark_multiseed)\n')


def _load_inputs():
    """Load the spectra and the sample information. Returns (X_all, meta).

    mmap_mode='r' means "don't pull the whole file into memory; read bits of
    it off the disk as needed". The spectra matrix is large and we only want
    a few thousand rows of it at a time.
    """
    need = {'X': os.path.join(DATA_DIR, 'X_spectra.npy'),
            'codes': os.path.join(DATA_DIR, 'spectra_codes.npy'),
            'meta': os.path.join(DATA_DIR, 'meta_matched.csv')}

    for k, p in need.items():
        if not os.path.exists(p):
            raise SystemExit(
                f"Missing {p}.\nRun train_amrnet_driams_a.py first; it writes "
                f"X_spectra.npy, spectra_codes.npy and meta_matched.csv.")

    X_all = np.load(need['X'], mmap_mode='r')
    codes = np.load(need['codes'], allow_pickle=True).astype(str)
    meta = pd.read_csv(need['meta'], low_memory=False, dtype={'code': str})
    print(f'Spectra matrix : {X_all.shape}')

    # No patient numbers means no grouped split is possible. Stop clearly
    # rather than quietly falling back to a random split.
    if GROUP_COL not in meta.columns:
        raise SystemExit(
            f"meta_matched.csv has no '{GROUP_COL}' column, so a grouped split "
            f"cannot be built.\nColumns present: {list(meta.columns)[:15]} ...\n"
            f"Re-run train_amrnet_driams_a.py against the DRIAMS-A id folder "
            f"that contains the *_strat.csv files.")

    # Put the information rows in the SAME order as the spectra rows. Get
    # this wrong and every label is attached to the wrong spectrum.
    meta = meta.set_index('code').reindex(codes)

    if meta[GROUP_COL].isna().any():
        n = int(meta[GROUP_COL].isna().sum())
        print(f'WARNING: {n} spectra have no {GROUP_COL}; they are dropped.')

    return X_all, meta


def _prepare_task(X_all, meta, species, antibiotic):
    """Pick out one task's records and split them by patient.

    Returns None if this task cannot be built.
    Otherwise returns the six arrays plus the label and patient lists.
    """
    # Keep only this species, and only records that have a patient number.
    sel = (meta['species'] == species).values & meta[GROUP_COL].notna().values
    sub = meta[sel]

    if antibiotic not in sub.columns:
        print(f'[skip] no {antibiotic} column')
        return None

    y_raw = sub[antibiotic].map(parse_label)
    keep = y_raw.notna().values          # drop 'I' and missing results

    pos = np.where(sel)[0][keep]         # which rows of X_spectra we need
    y = y_raw[keep].astype(int).values
    groups = sub[GROUP_COL].values[keep].astype(str)

    tr, va, te = grouped_split(y, groups, SPLIT_SEED)

    # Pull just this task's rows off the disk.
    X = np.asarray(X_all[pos], dtype=np.float32)

    # ---- scaling ----
    # Put every input on a comparable footing (roughly mean 0, spread 1).
    # IMPORTANT: fit_transform on TRAIN only, then transform on val and test.
    # Fitting on everything would leak information about the test records
    # into the training data - a subtle version of the exact problem this
    # script is about.
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X[tr]).astype(np.float32)
    X_val = scaler.transform(X[va]).astype(np.float32)
    X_test = scaler.transform(X[te]).astype(np.float32)
    y_train, y_val, y_test = y[tr], y[va], y[te]
    del X                                 # free the memory

    return X_train, y_train, X_val, y_val, X_test, y_test, y, groups


def _train_all_three(tag, seed, X_train, y_train, X_val, y_val, X_test, y_test):
    """Train all three models once, with one seed.

    Returns two dictionaries of scores: one for the test records, one for
    validation (needed to choose the cut-off).
    """
    probs_test, probs_val = {}, {}

    # ---- model 1: random forest ----
    # Many small decision trees voting. No training loop needed.
    # class_weight='balanced' makes rare resistant records count for more,
    # so the forest doesn't just answer "susceptible" every time.
    set_seed(seed)
    rf = RandomForestClassifier(n_estimators=100, class_weight='balanced',
                                random_state=seed, n_jobs=-1)   # n_jobs=-1: all CPU cores
    rf.fit(X_train, y_train)
    probs_test['RandomForest'] = rf.predict_proba(X_test)[:, 1]   # [:, 1] = P(resistant)
    probs_val['RandomForest'] = rf.predict_proba(X_val)[:, 1]
    del rf

    # ---- models 2 and 3: the two neural networks ----
    for name, ctor in (('MSDeepAMR_Adapted', MSDeepAMR), ('AMRNet', AMRNet)):
        set_seed(seed)
        model = ctor().to(DEVICE)

        # Check the model is the size the paper says. If someone edited the
        # architecture, stop here rather than publish numbers for a model
        # that is not the one described.
        n_par = count_parameters(model)
        if n_par != EXPECTED_PARAMS[name]:
            raise SystemExit(
                f"{name}: built {n_par:,} parameters, the manuscript "
                f"reports {EXPECTED_PARAMS[name]:,}. Architecture drift; "
                f"refusing to continue.")

        model, _, _, _ = train_neural_model(
            model, X_train, y_train, X_val, y_val, f'{tag}-{name}-s{seed}')

        probs_test[name] = predict_proba_nn(model, X_test)
        probs_val[name] = predict_proba_nn(model, X_val)

        # Free the graphics card before building the next model, or a 6 GB
        # card runs out partway through.
        del model
        if DEVICE.type == 'cuda':
            torch.cuda.empty_cache()

    return probs_test, probs_val


def _score_models(species, antibiotic, seed, y_test, y_val,
                  probs_test, probs_val, rows, thr_rows):
    """Score all three models and record the results."""
    for name in MODELS:
        m = calculate_metrics(y_test, probs_test[name])
        rows.append(dict(Species=species, Antibiotic=antibiotic, Model=name,
                         Seed=seed, Split='patient_grouped', **m))

        # Also score with the cut-off chosen on validation.
        t = pick_threshold(y_val, probs_val[name])
        yh = (probs_test[name] >= t).astype(int)
        thr_rows.append(dict(
            Species=species, Antibiotic=antibiotic, Model=name, Seed=seed,
            threshold_fixed=0.5, F1_at_0p5=m['F1'],
            threshold_from_val=t,
            F1_at_val_threshold=f1_score(y_test, yh, zero_division=0),
            AUROC=m['AUROC']))

        print(f'  seed {seed} | {name:<18} AUROC {m["AUROC"]:.4f} '
              f'AP {m["Average_Precision"]:.4f} F1 {m["F1"]:.4f} '
              f'| t*={t:.2f} F1* {thr_rows[-1]["F1_at_val_threshold"]:.4f}')


def _run_tests(species, antibiotic, seed, y_test, probs_test, dl_rows):
    """Test AMRNet against each of the other two models.

    Two tests per seed. Holm correction then allows for having run two at
    once: run several tests and a one-in-twenty fluke stops being unlikely,
    so without correcting you end up reporting noise as a discovery.
    """
    raw, labels = [], []

    for ref, comp in ((a, b) for a in ['AMRNet'] for b in
                      ['RandomForest', 'MSDeepAMR_Adapted']):
        z, p = paired_delong_test(y_test, probs_test[ref], probs_test[comp])
        raw.append(p)
        labels.append((ref, comp, z, p))

    for (ref, comp, z, p), padj in zip(labels, holm_adjust(np.array(raw))):
        dl_rows.append(dict(
            Species=species, Antibiotic=antibiotic, Seed=seed,
            Reference=ref, Comparator=comp,
            AUROC_reference=roc_auc_score(y_test, probs_test[ref]),
            AUROC_comparator=roc_auc_score(y_test, probs_test[comp]),
            Delta_AUROC=roc_auc_score(y_test, probs_test[ref])
            - roc_auc_score(y_test, probs_test[comp]),
            z=z, Raw_p=p, Holm_p=padj,
            Significant=bool(padj < 0.05) if np.isfinite(padj) else False))


def _summarise(per_seed):
    """Average each model's scores across the seeds, and attach the old ones.

    The old random-split numbers go in the same table so the drop can be
    read off directly. If that file isn't there, the comparison columns are
    simply left out rather than the script failing.
    """
    metrics = ['AUROC', 'Average_Precision', 'F1', 'Accuracy', 'Precision', 'Recall']
    summ = (per_seed.groupby(['Species', 'Antibiotic', 'Model'])[metrics]
            .agg(['mean', 'std']).reset_index())
    summ.columns = ['_'.join(c).rstrip('_') for c in summ.columns]

    if os.path.exists(RANDOM_SPLIT_SUMMARY):
        rnd = pd.read_csv(RANDOM_SPLIT_SUMMARY)
        cols = {'AUROC_mean': 'AUROC_random', 'Average_Precision_mean': 'AP_random',
                'F1_mean': 'F1_random'}
        rnd = rnd[['Species', 'Antibiotic', 'Model'] + list(cols)].rename(columns=cols)
        summ = summ.merge(rnd, on=['Species', 'Antibiotic', 'Model'], how='left')

        # random MINUS grouped, so a POSITIVE number = the old split flattered us
        summ['AUROC_drop'] = summ['AUROC_random'] - summ['AUROC_mean']
        summ['AP_drop'] = summ['AP_random'] - summ['Average_Precision_mean']
    else:
        print(f'(no random-split summary at {RANDOM_SPLIT_SUMMARY}; '
              f'comparison columns omitted)')

    return summ


def _print_results(summ, thr, t_start):
    """Print the final comparison table and what it means."""
    print('=' * 74)
    print('RESULT: patient-grouped vs the published random split')
    print('=' * 74)

    has_cmp = 'AUROC_random' in summ.columns
    head = f'{"Species":<24}{"Model":<20}{"AUROC grouped":<16}'
    print(head + ('AUROC random    drop' if has_cmp else ''))

    for _, r in summ.iterrows():
        # With only one seed there is no spread to report.
        sd = ('   n/a' if pd.isna(r['AUROC_std'])
              else f'{r["AUROC_std"]:.4f}')
        line = (f'{r["Species"][:22]:<24}{r["Model"]:<20}'
                f'{r["AUROC_mean"]:.4f} +- {sd}  ')
        if has_cmp and pd.notna(r.get('AUROC_random')):
            line += f'{r["AUROC_random"]:.4f}          {r["AUROC_drop"]:+.4f}'
        print(line)

    if has_cmp:
        d = summ['AUROC_drop'].dropna()
        if len(d):
            print(f'\nMean AUROC lost to grouping: {d.mean():+.4f} '
                  f'(range {d.min():+.4f} to {d.max():+.4f})')
            print('The column is random minus grouped, so a POSITIVE number')
            print('means the random split was optimistic by that much.')

    print('\nThreshold chosen on validation, applied to test:')
    g = thr.groupby(['Species', 'Model'])[['F1_at_0p5', 'F1_at_val_threshold']].mean()
    for (sp, mo), r in g.iterrows():
        print(f'  {sp[:22]:<24}{mo:<20}F1 {r["F1_at_0p5"]:.4f} -> '
              f'{r["F1_at_val_threshold"]:.4f}  ({r["F1_at_val_threshold"]-r["F1_at_0p5"]:+.4f})')

    mins = (time.time() - t_start) / 60
    print(f'\nFinished in {mins:.1f} min. Files written to {OUT_DIR}')
    print('Report the grouped numbers as the primary result; they are the ones')
    print('that cannot be explained by the same patient sitting on both sides.')


def main():
    """The whole patient-grouped benchmark, start to finish."""
    t_start = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)

    _print_header()
    X_all, meta = _load_inputs()

    rows, dl_rows, thr_rows = [], [], []

    # ---- Outer loop: the three species-antibiotic tasks ----
    for species, antibiotic in TASKS.items():
        tag = f'{species.replace(" ", "_")}_{antibiotic}'

        prepared = _prepare_task(X_all, meta, species, antibiotic)
        if prepared is None:
            continue
        X_train, y_train, X_val, y_val, X_test, y_test, y, groups = prepared

        print('=' * 74)
        print(f'{species} / {antibiotic}')
        print(f'  records {len(y):>5} from {len(set(groups)):>5} patients')
        print(f'  train {len(y_train):>5} (R {y_train.sum():>4}, '
              f'{y_train.mean()*100:.1f}%) | val {len(y_val):>4} (R {y_val.sum():>3}) '
              f'| test {len(y_test):>4} (R {y_test.sum():>3})')
        print('  no patient appears on two sides (checked)')

        # ---- Inner loop: repeat the whole thing once per seed ----
        for seed in SEEDS:
            probs_test, probs_val = _train_all_three(
                tag, seed, X_train, y_train, X_val, y_val, X_test, y_test)

            _score_models(species, antibiotic, seed, y_test, y_val,
                          probs_test, probs_val, rows, thr_rows)

            _run_tests(species, antibiotic, seed, y_test, probs_test, dl_rows)

            # Save every record's score, so the tests can be redone later
            # without retraining anything.
            pd.DataFrame({'True_Label': y_test,
                          'RF_Probability': probs_test['RandomForest'],
                          'MSDeepAMR_Probability': probs_test['MSDeepAMR_Adapted'],
                          'AMRNet_Probability': probs_test['AMRNet']}).to_csv(
                os.path.join(OUT_DIR, f'{tag}_grouped_predictions_seed{seed}.csv'),
                index_label='Test_Index')
        print()

    if not rows:
        raise SystemExit('Nothing ran.')

    # ---- Save everything ----
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(os.path.join(OUT_DIR, 'grouped_per_seed.csv'), index=False)

    pd.DataFrame(dl_rows).to_csv(
        os.path.join(OUT_DIR, 'grouped_delong_per_seed.csv'), index=False)

    thr = pd.DataFrame(thr_rows)
    thr.to_csv(os.path.join(OUT_DIR, 'grouped_thresholds.csv'), index=False)

    summ = _summarise(per_seed)
    summ.to_csv(os.path.join(OUT_DIR, 'grouped_summary.csv'), index=False)

    _print_results(summ, thr, t_start)


if __name__ == '__main__':
    # Only runs when someone types `python benchmark_patient_grouped.py`.
    main()
