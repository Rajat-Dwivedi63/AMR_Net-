"""
validation_threshold.py
=======================

THIS SCRIPT DOES TWO SEPARATE JOBS
-----------------------------------
PART 1 picks a better cut-off, honestly.
PART 2 checks whether a patient-grouped split is even possible.

Neither part trains anything. Both run in well under a minute.


PART 1: WHAT IS A "CUT-OFF" AND WHY DOES IT MATTER?
----------------------------------------------------
The model gives each record a score between 0 and 1. But a doctor needs a
yes or no, not a 0.63. So somewhere we have to draw a line:

    score above the line -> "we think this is resistant"
    score below the line -> "we think this is susceptible"

That line is the cut-off. The whole paper used 0.5, because 0.5 is the
obvious choice. It is also the WRONG choice on all three tasks.

How wrong? For K. pneumoniae, moving the line from 0.5 down to about 0.09
lifts the F1 score from 0.40 to 0.60. Same model, same predictions, same
data. One number changed.

THE CATCH, AND WHY THIS SCRIPT EXISTS:
You cannot pick the line by trying every value on your test data and
keeping the best. That is cheating - you would be tuning to the exam
paper, and the result would look better than the model really is.

So we use the VALIDATION records instead. Those were never scored on.
We find the best line there, then apply that same line, unchanged, to
the test records. Nothing is chosen using the test data.

NO TRAINING HAPPENS HERE. The three saved AMRNet models are loaded and
run forward once each.


PART 2: THE GROUPING AUDIT
--------------------------
The paper lists patient-level splitting as a limitation. This part checks
whether DRIAMS actually supports it, and prints the evidence.

It matters because one patient often gives several samples, usually of the
same strain, so their spectra look nearly identical. If some land in
training and some in testing, the model scores well by recognising the
patient rather than detecting resistance.

The conclusion at the end is worked out from what is actually in the
files - it is not written in advance.


WHAT IT WRITES OUT
------------------
  processed/threshold/validation_threshold.csv   one row per task per rule
  processed/threshold/grouping_audit.txt         the Part 2 evidence
  processed/threshold/patient_groups.csv         code -> patient, if found


HOW TO RUN IT
-------------
    python validation_threshold.py

Works from any folder; the script finds its own files.
"""

import os
import glob

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score,
                             precision_score, recall_score, accuracy_score,
                             roc_curve)


# =============================================================================
# PART A - FINDING THE FILES
#
# Hard-coded paths only work on one computer. This works out where it is and
# looks around, so the script runs from any folder.
# =============================================================================

def _repo_root(start, markers=('requirements.txt', 'README.md', 'LICENSE'), levels=3):
    """Walk up from `start` looking for the top of the project.

    We know we are at the top when we see a file that only lives there,
    like README.md. Give up after `levels` steps.
    """
    folder = start
    for _ in range(levels + 1):
        if any(os.path.exists(os.path.join(folder, name)) for name in markers):
            return folder

        parent = os.path.dirname(folder)
        if parent == folder:       # reached the drive root
            break
        folder = parent

    return start


def _pick_dir(candidates, *required_patterns):
    """First folder in the list that exists AND holds the files we need."""
    for folder in candidates:
        if not folder or not os.path.isdir(folder):
            continue
        if all(glob.glob(os.path.join(folder, p)) for p in required_patterns):
            return folder
    return None


HERE = os.path.dirname(os.path.abspath(__file__))
REPO = _repo_root(HERE)
IN_COLAB = os.path.exists('/content/drive/MyDrive')
ROOT = os.environ.get('AMRNET_ROOT', '/content/drive/MyDrive/TL-MALDI-AMR')

_PROCESSED = [
    os.path.join(REPO, 'processed'),
    os.path.join(REPO, 'amrnet_data', 'processed'),
    os.path.join(REPO, 'processed_v2'),
    os.path.join(ROOT, 'processed_v2') if IN_COLAB else None,
    os.path.join(ROOT, 'processed') if IN_COLAB else None,
]
_PROCESSED_FALLBACK = (os.path.join(ROOT, 'processed_v2') if IN_COLAB
                       else os.path.join(REPO, 'processed'))

DATA_DIR = (os.environ.get('AMRNET_SAVE_DIR')
            or _pick_dir(_PROCESSED, '*.npz')
            or _PROCESSED_FALLBACK)

OUT_DIR = os.path.join(DATA_DIR, 'threshold')
RAW_DIR = os.path.join(REPO, 'data')

TASKS = ['Escherichia_coli_Ciprofloxacin',
         'Klebsiella_pneumoniae_Ceftriaxone',
         'Staphylococcus_aureus_Oxacillin']

# The model size reported in the paper. If someone edits the model and
# changes its size, we stop rather than quietly producing wrong numbers.
EXPECTED_PARAMS = 42_432_625


# =============================================================================
# PART B - THE MODEL
#
# Copied exactly from train_amrnet_driams_a.py. It must match, or the saved
# weights will not load. The size check below enforces that.
# =============================================================================

class AMRNet(nn.Module):
    """AMRNet: a gate that sets 6,000 volume sliders, then a few thinking layers.

    THE GATE: picture a mixing desk with one volume slider per position in
    the spectrum. Each sits between 0 and 1. A slider at 1 lets that
    position through; at 0 it silences it. The model sets all 6,000 itself.

    (The gate is called "attention" here for historical reasons.)
    """

    def __init__(self, input_dim=6000, hidden_dims=(1024, 256, 64), dropout=0.3):
        super().__init__()

        # The gate. Sigmoid squashes every slider into the range 0..1.
        self.attention = nn.Sequential(nn.Linear(input_dim, input_dim), nn.Sigmoid())

        # The thinking part: squeeze 6000 -> 1024 -> 256 -> 64.
        layers = []
        prev_dim = input_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev_dim, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            prev_dim = h
        self.backbone = nn.Sequential(*layers)

        self.classifier = nn.Linear(prev_dim, 1)     # 64 numbers -> 1 answer

    def forward(self, x, return_attention=False):
        """Run one batch of spectra through the model."""
        attn_weights = self.attention(x)                 # work out the 6000 sliders
        features = self.backbone(x * attn_weights)       # apply them, then think
        logits = self.classifier(features).squeeze(-1)   # one number per record

        return (logits, attn_weights) if return_attention else logits


def predict(model, X, device, batch=512):
    """Ask the model for its scores. Returns one 0..1 number per record.

    model.eval() MATTERS. It switches dropout off and changes how BatchNorm
    works. In training mode, BatchNorm would use each batch's own statistics
    and the scores would come out different. Forgetting this line is one of
    the most common ways to get quietly wrong answers.
    """
    model.eval()

    out = []
    with torch.no_grad():                 # we are asking, not teaching
        for i in range(0, len(X), batch):
            xb = torch.from_numpy(X[i:i + batch]).float().to(device)
            # sigmoid turns the model's raw output into a 0..1 probability
            out.append(torch.sigmoid(model(xb)).cpu().numpy())

    return np.concatenate(out)


def metrics_at(y, p, t):
    """Score the predictions when the cut-off is set to `t`.

      f1                  - balances catching resistant cases against false alarms
      precision           - of the records we flagged, how many really were resistant?
      recall              - of the resistant records, how many did we catch?
      accuracy            - how many decisions were right (misleading when
                            resistance is rare: say "susceptible" always and
                            you still score 85%)
      predicted_resistant - how many records got flagged in total
    """
    yh = (p >= t).astype(int)             # True/False -> 1/0
    return dict(threshold=round(float(t), 4),
                f1=f1_score(y, yh, zero_division=0),
                precision=precision_score(y, yh, zero_division=0),
                recall=recall_score(y, yh, zero_division=0),
                accuracy=accuracy_score(y, yh),
                predicted_resistant=int(yh.sum()))


# =============================================================================
# PART 1 - PICK THE CUT-OFF ON VALIDATION, APPLY IT TO TEST
# =============================================================================

def run_thresholds():
    """For each task: find the best cut-off on validation, use it on test.

    Two different rules for "best" are tried, because they disagree about
    what matters:

      val_max_F1   - the cut-off that gives the best F1 on validation.
                     Cares about getting flags right.
      val_youden_J - the cut-off that maximises (catch rate - false alarm
                     rate). Treats missing a case and raising a false alarm
                     as equally bad.

    Both are compared against the fixed 0.5 the paper currently uses.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device       : {device}')
    print(f'Data folder  : {DATA_DIR}')
    print(f'Output folder: {OUT_DIR}\n')

    # Every cut-off worth trying: 0.01, 0.02, ... 0.99
    grid = np.round(np.arange(0.01, 1.00, 0.01), 2)
    rows = []

    for tag in TASKS:
        npz_path = os.path.join(DATA_DIR, f'{tag}.npz')
        ckpt_path = os.path.join(DATA_DIR, f'{tag}_model.pt')

        # Skip politely rather than crashing, so one missing file does not
        # stop the other two tasks from running.
        if not os.path.exists(npz_path):
            print(f'[skip] {tag}: {npz_path} not found'); continue
        if not os.path.exists(ckpt_path):
            print(f'[skip] {tag}: {ckpt_path} not found'); continue

        z = np.load(npz_path)
        missing = [k for k in ('X_val', 'y_val', 'X_test', 'y_test') if k not in z]
        if missing:
            print(f'[skip] {tag}: npz lacks {missing}'); continue

        # val  = never scored on, so safe to choose the cut-off here
        # test = the final exam
        Xv, yv = z['X_val'], z['y_val'].reshape(-1).astype(int)
        Xt, yt = z['X_test'], z['y_test'].reshape(-1).astype(int)

        # ---- load the saved model ----
        model = AMRNet().to(device)

        n_par = sum(p.numel() for p in model.parameters())
        assert n_par == EXPECTED_PARAMS, (
            f'{tag}: architecture drift. Built {n_par:,} parameters, the '
            f'manuscript reports {EXPECTED_PARAMS:,}. Refusing to continue.')

        # A checkpoint is just the trained numbers. We rebuild the empty
        # model above, then pour the learned values into it.
        model.load_state_dict(torch.load(ckpt_path, map_location=device))

        pv = predict(model, Xv, device)      # scores on validation
        pt = predict(model, Xt, device)      # scores on test

        print(f'=== {tag.replace("_", " ")} ===')
        print(f'  validation n={len(yv):>4} R={yv.sum():>3}   '
              f'test n={len(yt):>4} R={yt.sum():>3}')
        print(f'  test AUROC {roc_auc_score(yt, pt):.4f}   '
              f'AP {average_precision_score(yt, pt):.4f}   '
              f'(ranking does not depend on the cut-off)')

        # ---- RULE A: best F1 on validation ----
        # Try every cut-off on the VALIDATION records only, keep the winner.
        f1v = [f1_score(yv, (pv >= t).astype(int), zero_division=0) for t in grid]
        t_f1 = float(grid[int(np.argmax(f1v))])

        # ---- RULE B: Youden's J on validation ----
        # J = true positive rate - false positive rate. Highest J wins.
        fpr, tpr, thr = roc_curve(yv, pv)
        t_j = float(thr[int(np.argmax(tpr - fpr))])
        t_j = float(min(max(t_j, 0.01), 0.99))   # keep it inside a sane range

        # ---- Apply all three cut-offs to the TEST records ----
        for rule, t in (('fixed_0.5', 0.5),
                        ('val_max_F1', t_f1),
                        ('val_youden_J', t_j)):
            m = metrics_at(yt, pt, t)
            m.update(task=tag, rule=rule,
                     val_threshold_source=('none' if rule == 'fixed_0.5'
                                           else 'validation split'),
                     test_auroc=roc_auc_score(yt, pt),
                     test_ap=average_precision_score(yt, pt),
                     n_test=len(yt), n_test_resistant=int(yt.sum()))
            rows.append(m)
            print(f'  {rule:<13} t={m["threshold"]:<5} '
                  f'F1={m["f1"]:.4f}  P={m["precision"]:.4f}  '
                  f'R={m["recall"]:.4f}  acc={m["accuracy"]:.4f}  '
                  f'flagged={m["predicted_resistant"]}')

        # How much did we gain just by moving the line?
        base = [r for r in rows if r['task'] == tag and r['rule'] == 'fixed_0.5'][0]
        best = [r for r in rows if r['task'] == tag and r['rule'] == 'val_max_F1'][0]
        print(f'  -> F1 change from honest re-thresholding: '
              f'{best["f1"] - base["f1"]:+.4f}\n')

    if not rows:
        print('Nothing ran. Check that the .npz and _model.pt files are in '
              f'{DATA_DIR}.')
        return None

    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.DataFrame(rows)[['task', 'rule', 'threshold', 'val_threshold_source',
                             'f1', 'precision', 'recall', 'accuracy',
                             'predicted_resistant', 'n_test', 'n_test_resistant',
                             'test_auroc', 'test_ap']]
    out = os.path.join(OUT_DIR, 'validation_threshold.csv')
    df.to_csv(out, index=False)
    print(f'Wrote {out}')
    return df


# =============================================================================
# PART 2 - IS A PATIENT-GROUPED SPLIT POSSIBLE?
# =============================================================================

def grouping_audit():
    """Look in the DRIAMS metadata for a patient identifier, and measure the damage.

    Everything printed here is also saved to a text file, so the paper can
    cite its own output instead of an assumption.
    """
    lines = []

    def say(s=''):
        """Print to screen AND remember it for the saved file."""
        print(s)
        lines.append(s)

    say('=' * 70)
    say('GROUPING AUDIT: can DRIAMS support a patient-level split?')
    say('=' * 70)

    # ---- Step 1: read the metadata, carefully ----
    # A year folder can hold several versions of the same records
    # (e.g. 2018_clean.csv AND 2018_strat.csv). Reading both would count
    # every record twice and make nonsense of everything below. So we take
    # the richest version per year, then remove any leftover duplicates.
    id_root = os.path.join(RAW_DIR, 'DRIAMS-A', 'id')
    years = sorted(glob.glob(os.path.join(id_root, '*')))

    if not years:
        say(f'DRIAMS-A metadata not found under {id_root}')
        say('Download DRIAMS from doi:10.5061/dryad.bzkh1899q to run this part.')
        return lines

    frames = []
    for ydir in years:
        if not os.path.isdir(ydir):
            continue

        cands = sorted(glob.glob(os.path.join(ydir, '*.csv')))
        if not cands:
            continue

        # "Richest" = most columns. The fuller file has the patient numbers.
        best, best_ncol = None, -1
        for c in cands:
            try:
                ncol = pd.read_csv(c, nrows=1, low_memory=False).shape[1]
            except Exception:
                continue        # unreadable file, just skip it
            if ncol > best_ncol:
                best, best_ncol = c, ncol

        if best is None:
            continue

        say(f'  using {os.path.relpath(best, id_root)} ({best_ncol} columns; '
            f'{len(cands)} variant(s) present)')
        d = pd.read_csv(best, low_memory=False)
        d['_year'] = os.path.basename(ydir)
        frames.append(d)

    A = pd.concat(frames, ignore_index=True)

    if 'code' in A.columns:
        before = len(A)
        A = A.drop_duplicates(subset='code', keep='first')
        if before != len(A):
            say(f'  dropped {before - len(A):,} duplicate spectrum codes')

    say('')
    say(f'DRIAMS-A metadata rows : {len(A):,}')

    # ---- Step 2: separate the useful columns from the antibiotic results ----
    # Most columns just hold S / R / I / - (susceptible, resistant,
    # intermediate, no result). Those are results, not identifiers. Anything
    # holding other kinds of value is worth a look.
    amr_vocab = set('SRI-')
    non_amr = []
    for c in A.columns:
        vals = A[c].dropna().astype(str).unique()[:80]
        if not all(set(v) <= amr_vocab or '(' in v for v in vals):
            non_amr.append(c)

    say(f'Non-antibiotic columns : {non_amr}')
    say('')
    say('A patient-grouped split needs a column that repeats across rows,')
    say('so that two spectra can be recognised as coming from one patient.')
    say('')

    for c in non_amr:
        nn, u = A[c].notna().sum(), A[c].nunique()
        if not nn:
            continue

        # A column is only useful for grouping if the same value appears on
        # several rows. One unique value per row groups nothing.
        if c == '_year':
            verdict = 'added by this script, not DRIAMS'
        elif c.startswith('Unnamed'):
            verdict = 'saved row index, not an identifier'
        elif c in ('species', 'laboratory_species'):
            verdict = 'groups rows, but by organism, not patient'
        elif 1 < u < nn * 0.9:
            verdict = 'GROUPS ROWS -- candidate'
        else:
            verdict = 'unique per row / unusable'

        say(f'  {c:<22} {u:>7,} distinct over {nn:>7,} rows   {verdict}')

    # ---- Step 3: is there a patient column? ----
    # Decided by what is actually in the file. The conclusion at the end
    # follows from this, rather than being written in advance.
    PATIENT_KEYS = ['patient_no', 'patient_id', 'patient', 'pat_no',
                    'case_no', 'episode_no', 'order_no']
    found = [c for c in PATIENT_KEYS if c in A.columns and A[c].notna().any()]

    say('')
    say(f'Patient-like identifier columns found: {found if found else "NONE"}')

    key = found[0] if found else None
    leak = []

    # ---- Step 4: if we found one, measure how bad the overlap is ----
    if key:
        say(f'Using "{key}" as the grouping key.')
        say('')
        say('LEAKAGE CHECK -- how much of each task is repeat patients?')

        TASK_AB = {'Escherichia coli': 'Ciprofloxacin',
                   'Klebsiella pneumoniae': 'Ceftriaxone',
                   'Staphylococcus aureus': 'Oxacillin'}

        for sp, ab in TASK_AB.items():
            if 'species' not in A.columns or ab not in A.columns:
                continue

            # Keep only this species, with a usable S or R result.
            s = A[(A['species'] == sp) & A[ab].notna()].copy()
            s = s[s[ab].astype(str).str.match(r'^[SR]')]
            s = s[s[key].notna()]
            if not len(s):
                continue

            n = len(s)                      # how many records
            npat = s[key].nunique()         # how many different patients
            vc = s[key].value_counts()

            # Can one patient be both resistant and susceptible? Worth
            # knowing: it proves these are not just duplicate measurements.
            y = s[ab].astype(str).str[0].map({'R': 1, 'S': 0})
            disagree = s.assign(_y=y).groupby(key)._y.nunique().gt(1).sum()

            # If 100 records come from 50 patients, 50 records (50%) are repeats.
            pct = (n - npat) / n * 100
            leak.append((sp, n, npat, pct, disagree))

            say(f'  {sp:<24} {n:>5,} records from {npat:>5,} patients '
                f'({n / npat:.2f} each)')
            say(f'  {"":24} {n - npat:>5,} records ({pct:.1f}%) share a patient '
                f'with another record')
            say(f'  {"":24} {(vc > 1).sum():>5,} patients contribute more than one')
            say(f'  {"":24} {disagree:>5,} patients disagree with themselves on R/S')

        # Save the mapping so the grouped benchmark can use it directly.
        os.makedirs(OUT_DIR, exist_ok=True)
        if 'code' in A.columns:
            A[['code', key]].rename(columns={key: 'group'}).to_csv(
                os.path.join(OUT_DIR, 'patient_groups.csv'), index=False)
            say('')
            say(f'  Wrote patient_groups.csv (code -> {key}) for a grouped split.')

    # ---- Step 5: state the conclusion, based on what was found ----
    say('')
    say('CONCLUSION')

    if key:
        worst = max((l[3] for l in leak), default=0.0)
        say(f'  DRIAMS-A DOES carry a patient-level identifier ("{key}").')
        say('  A patient-grouped split is therefore possible, and it is needed:')
        say(f'  up to {worst:.0f}% of records in a task share a patient with')
        say('  another record, so a random split puts the same patient on both')
        say('  sides. Scores from a random split are optimistic by an unknown')
        say('  amount until a grouped split is run.')
        say('')
        say('  NOTE ON PRIVACY: patient and case numbers, and acquisition')
        say('  dates, are quasi-identifiers. Any statement that the data held')
        say('  no identifiable fields should be reworded to match this.')
    else:
        say('  No patient, case or episode identifier was found in the files')
        say('  that were read. A patient-grouped split cannot be built from')
        say('  them. Check whether a richer metadata variant exists before')
        say('  citing this as a property of DRIAMS itself.')

    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, 'grouping_audit.txt')
    with open(out, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')
    print(f'\nWrote {out}')

    return lines


if __name__ == '__main__':
    # Only runs when someone types `python validation_threshold.py`.
    print('=' * 70)
    print('PART 1: decision threshold chosen on validation, applied to test')
    print('=' * 70 + '\n')
    run_thresholds()
    print()
    grouping_audit()
