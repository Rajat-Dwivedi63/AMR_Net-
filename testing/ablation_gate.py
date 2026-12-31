"""
ablation_gate.py
================

WHAT THIS SCRIPT DOES, IN ONE SENTENCE
--------------------------------------
It asks a simple question: does AMRNet's "gate" actually do anything useful,
or is it 36 million numbers doing nothing?


WHAT IS THE GATE?
-----------------
Picture a music mixing desk with 6,000 volume sliders - one slider for each
position in the spectrum. Each slider sits somewhere between 0 and 1.

    slider at 1   -> that position passes through fully
    slider at 0   -> that position is silenced
    slider at 0.5 -> half gets through

AMRNet sets all 6,000 sliders itself, and before setting any ONE slider it
looks at the WHOLE spectrum. The hope was that it would learn to turn up
the positions that reveal resistance and turn down the rest.

The cost is enormous. 6,000 sliders, each connected to all 6,000 inputs:

    6000 x 6000 = 36,000,000 numbers

That is 85% of the entire model. So it had better be earning its keep.


WHY THIS TEST NEEDED THREE VERSIONS, NOT TWO
--------------------------------------------
The obvious test is "with gate" against "without gate". But that test
cannot answer the question, and here is why.

Removing the gate removes TWO things at once: the gating idea, AND 36
million numbers. If the smaller model does worse, you cannot tell which
loss caused it. Maybe gating helps. Or maybe any big model would have done
just as well.

So we train a third version. It keeps the same 36 million numbers, but
instead of MULTIPLYING the spectrum by them, it ADDS them in the ordinary
way every neural network does. Same size, different mechanism.

    1. gated       the real AMRNet                     42,432,625 numbers
    2. nogate      gate deleted entirely                6,426,625 numbers
    3. densematch  same size as gated, but adds        42,444,625 numbers

Version 3 is the one that settles it. It is within 0.03% of the real
model's size, so if it performs the same, the gating idea itself adds
nothing. Size was never the question.


WHAT WE FOUND
-------------
No difference anywhere. Six statistical tests, none close to significant
(p between 0.527 and 0.946). On K. pneumoniae the SMALLEST model was
actually the best of the three.

So: 85% of the network buys no measurable accuracy, and a model 6.6 times
smaller does the same job.

This also settles a second question. The paper checks whether the gate's
favourite positions line up with known resistance proteins (the CARD
analysis), and finds nothing. Once you know the gate does nothing, that
null result stops being a puzzle - there was never any signal in those
sliders to find.


WHAT IT WRITES OUT
------------------
Into processed/ablation/ :

  ablation_gate_per_seed.csv       every single run
  ablation_gate_summary.csv        averages across runs
  ablation_gate_delong.csv         the statistical tests
  <task>_predictions_seed<n>.csv   one score per record


HOW TO RUN IT
-------------
    python -u ablation_gate.py

This is the slowest script in the project: 3 versions x 3 tasks x 5 seeds
= 45 training runs. Several hours on a GPU, far longer on a CPU.

Quick check first (a few minutes):

    PowerShell:  $env:AMRNET_ABLATION_SEEDS=1; $env:AMRNET_ABLATION_EPOCHS=2
    Linux/Mac:   AMRNET_ABLATION_SEEDS=1 AMRNET_ABLATION_EPOCHS=2 python -u ...
"""

import os
import glob
import gc
import random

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


# =============================================================================
# PART 1 - SETTINGS
# =============================================================================

# Repeat everything with five different random starting points.
BASE_SEED = 42
N_SEEDS = int(os.environ.get('AMRNET_ABLATION_SEEDS', '5'))
SEEDS = [BASE_SEED + i for i in range(N_SEEDS)]

EPOCHS = int(os.environ.get('AMRNET_ABLATION_EPOCHS', '60'))
BATCH_SIZE = int(os.environ.get('AMRNET_ABLATION_BATCH', '32'))
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5
PATIENCE = 15          # stop if 15 rounds pass with no improvement
THRESHOLD = 0.5        # score above this = "we predict resistant"

# The three jobs: one bacterium plus one antibiotic each.
PAIRS = [
    ('Escherichia_coli', 'Ciprofloxacin'),
    ('Klebsiella_pneumoniae', 'Ceftriaxone'),
    ('Staphylococcus_aureus', 'Oxacillin'),
]

# The three versions being compared. See the header for why there are three.
ARMS = ['gated', 'nogate', 'densematch']
REFERENCE_ARM = 'gated'                      # the real AMRNet
COMPARATORS = ['nogate', 'densematch']       # what we test it against


# =============================================================================
# PART 2 - FINDING THE DATA FILES
#
# Hard-coded paths only work on one computer. This works out where it is and
# looks around, so `python ablation_gate.py` runs from any folder.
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

OUTPUT_DIR = os.path.join(DATA_DIR, 'ablation')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Use the graphics card if there is one. Roughly ten times faster.
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def set_seed(seed):
    """Make the run repeatable.

    Computers don't make truly random numbers - they follow a recipe that
    only looks random. The seed is where that recipe starts. Same seed in,
    same numbers out.

    Set in four places because python, numpy and torch each keep their own
    separate random number generator.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =============================================================================
# PART 3 - FEEDING DATA TO THE MODELS
# =============================================================================

class SpectraDataset(Dataset):
    """Wraps our numbers in the format PyTorch expects.

    PyTorch only ever asks two things: "how many records?" and "give me
    record 7". These three methods answer that.
    """

    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)   # the spectra
        self.y = torch.tensor(y, dtype=torch.float32)   # resistant (1) or not (0)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def get_weighted_sampler(y):
    """Show rare resistant records more often during training.

    THE PROBLEM: only 15-29% of records are resistant. A lazy model could
    answer "susceptible" every time and still be right most of the time,
    scoring well while learning nothing.

    THE FIX: during training, pick rare records more often, so roughly half
    of every batch is resistant and the lazy answer stops paying off.

    Training only. Testing always uses the real mix.
    """
    y = np.asarray(y).astype(int)

    # How many of each class, e.g. [3483 susceptible, 1408 resistant]
    class_counts = np.bincount(y, minlength=2)

    # Rare class -> bigger weight. 1/1408 is bigger than 1/3483.
    class_weights = 1.0 / np.maximum(class_counts, 1)   # max() avoids divide-by-zero

    sample_weights = class_weights[y]       # each record gets its class's weight

    return WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.double),
        num_samples=len(sample_weights),
        replacement=True,                   # a record can be picked twice
    )


# =============================================================================
# PART 4 - THE THREE VERSIONS
#
# Everything is identical in all three - same thinking layers, same dropout,
# same training, same seeds. ONLY the first step differs. That is what makes
# this a fair test: any difference in the results has exactly one possible
# cause.
# =============================================================================

def _make_backbone(input_dim, hidden_dims, dropout):
    """Build the 'thinking' part, which is the same in all three versions.

    It squeezes the numbers down step by step: 6000 -> 1024 -> 256 -> 64.

    Each step has four pieces:
      Linear      - the actual squeezing
      BatchNorm1d - keeps the numbers a sensible size so training is stable
      ReLU        - turns negatives into zero, which lets the model learn
                    curved patterns instead of only straight-line ones
      Dropout     - randomly switches off 30% of connections while training,
                    so the model can't lean on any single clue
    """
    layers = []
    prev_dim = input_dim

    for h in hidden_dims:
        layers += [nn.Linear(prev_dim, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
        prev_dim = h

    return nn.Sequential(*layers), prev_dim


class AblationNet(nn.Module):
    """One model class that can be built in any of the three versions.

    Only the input block changes:

      arm='gated'       h = x * sigmoid(Wx + b)
                        The real AMRNet. Works out 6,000 volume sliders by
                        looking at the whole spectrum, then MULTIPLIES.

      arm='nogate'      h = x
                        No input block at all. The spectrum goes straight
                        into the thinking layers. 36 million fewer numbers.

      arm='densematch'  h = ReLU(BatchNorm(Wx + b))
                        Same 36 million numbers as 'gated', but it ADDS in
                        the ordinary way instead of multiplying.
                        THIS IS THE IMPORTANT COMPARISON - same size,
                        different mechanism.
    """

    def __init__(self, arm, input_dim=6000, hidden_dims=(1024, 256, 64), dropout=0.3):
        super().__init__()

        if arm not in ARMS:
            raise ValueError(f"Unknown arm '{arm}'; expected one of {ARMS}.")
        self.arm = arm

        if arm == 'gated':
            # Sigmoid is what squashes each slider into the range 0..1.
            self.gate = nn.Sequential(nn.Linear(input_dim, input_dim), nn.Sigmoid())

        elif arm == 'densematch':
            # Same shape of matrix, but an ordinary layer. No multiplying.
            self.pre = nn.Sequential(
                nn.Linear(input_dim, input_dim),
                nn.BatchNorm1d(input_dim),
                nn.ReLU(),
            )

        # 'nogate' deliberately has no input block at all.

        self.backbone, prev_dim = _make_backbone(input_dim, hidden_dims, dropout)
        self.classifier = nn.Linear(prev_dim, 1)     # 64 numbers -> 1 answer

    def forward(self, x):
        """Run one batch of spectra through the model."""
        if self.arm == 'gated':
            x = x * self.gate(x)        # MULTIPLY by the sliders
        elif self.arm == 'densematch':
            x = self.pre(x)             # ordinary layer, no multiplying
        # 'nogate': x passes through untouched

        # squeeze(-1) turns [[0.3], [0.8]] into [0.3, 0.8]
        return self.classifier(self.backbone(x)).squeeze(-1)


def count_parameters(model):
    """Count how many numbers inside the model get adjusted during training."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# =============================================================================
# PART 5 - TRAINING AND PREDICTING
# =============================================================================

def predict_proba(model, X, batch_size=64):
    """Ask a trained model for its answers. One 0..1 score per record.

    model.eval() matters. It switches dropout off and changes BatchNorm's
    behaviour. Forget it and the scores come out wrong.

    torch.no_grad() says "we are only asking, not teaching", which saves
    a lot of memory.
    """
    model.eval()

    # Labels are irrelevant when predicting, so pass zeros as a filler.
    loader = DataLoader(SpectraDataset(X, np.zeros(len(X))),
                        batch_size=batch_size, shuffle=False)

    out = []
    with torch.no_grad():
        for xb, _ in loader:
            # Models return raw numbers of any size; sigmoid squashes them
            # into 0..1 so they read as probabilities.
            out.append(torch.sigmoid(model(xb.to(DEVICE))).cpu().numpy().reshape(-1))

    return np.concatenate(out)


def train_arm(arm, X_train, y_train, X_val, y_val, seed):
    """Train ONE version of the model. Returns the best version of it.

    THE TRAINING LOOP, IN PLAIN WORDS:
      1. Show the model a batch of spectra.
      2. It guesses.
      3. Compare each guess with the real answer.
      4. Nudge every number inside so the guess would have been better.
      5. Repeat with the next batch.

    One full pass over the training data is an epoch.

    WHY WE KEEP A "BEST" COPY:
    Models improve for a while, then start memorising instead of learning.
    After that they get WORSE on new records while still looking fine on
    old ones. So after each epoch we test on records the model is NOT
    learning from, and keep a snapshot of whichever version scored best.

    Returns: (model, best validation score, best epoch, last epoch run)
    """
    set_seed(seed)       # same starting point for all three arms

    model = AblationNet(arm, input_dim=X_train.shape[1]).to(DEVICE)

    train_loader = DataLoader(
        SpectraDataset(X_train, y_train),
        batch_size=BATCH_SIZE,
        sampler=get_weighted_sampler(y_train),   # show resistant records more often
        drop_last=True,          # BatchNorm crashes on a final batch of one record
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE,
                                 weight_decay=WEIGHT_DECAY)
    criterion = nn.BCEWithLogitsLoss()    # measures how wrong a guess was

    best_auroc = -np.inf
    best_state = None
    best_epoch = 0
    no_improve = 0
    last_epoch = 0

    for epoch in range(EPOCHS):
        last_epoch = epoch + 1

        # ---- teach ----
        model.train()                     # dropout and BatchNorm go to learning mode
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)

            optimizer.zero_grad()         # forget the last batch's corrections
            loss = criterion(model(xb), yb)   # guess, then measure the error
            loss.backward()               # work out who to blame, layer by layer
            optimizer.step()              # apply the corrections

        # ---- check on records it is NOT learning from ----
        val_auroc = roc_auc_score(y_val, predict_proba(model, X_val))

        if val_auroc > best_auroc:
            best_auroc = val_auroc
            best_epoch = epoch + 1
            no_improve = 0

            # .clone() is essential. Without it we would store a pointer to
            # the live weights, and the "best" snapshot would keep changing
            # as training continued.
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                break                     # stopped improving, give up early

    if best_state is None:
        raise RuntimeError(f"No checkpoint recorded for arm '{arm}' (seed {seed}).")

    model.load_state_dict(best_state)     # rewind to the best version
    return model, best_auroc, best_epoch, last_epoch


def metrics(y_true, probs):
    """Score a model four ways. Each answers a different question.

      AUROC    - pick one resistant and one susceptible record at random.
                 How often does the resistant one score higher? 0.5 is
                 coin-flipping. Does not use a cut-off.
      AP       - like AUROC but honest when resistance is rare, which it is
                 here. Usually the number to trust.
      F1       - balances "how many flags were right" against "how many
                 resistant cases did we catch".
      Accuracy - how many decisions were right. MISLEADING when resistance
                 is rare: answer "susceptible" always and you score 85%.
    """
    preds = (probs >= THRESHOLD).astype(int)
    return {
        'AUROC': roc_auc_score(y_true, probs),
        'AP': average_precision_score(y_true, probs),
        'F1': f1_score(y_true, preds, zero_division=0),
        'Accuracy': accuracy_score(y_true, preds),
    }


# =============================================================================
# PART 6 - THE STATISTICS
#
# Version A scored 0.829 and version B scored 0.826. Is A really better, or
# did it just get a friendlier test set? That is what this part answers.
#
# Same implementation as benchmark_multiseed.py, so the numbers here are
# directly comparable with the published tables.
# =============================================================================

def delong_roc_variance(ground_truth, predictions):
    """The maths behind the DeLong test.

    THE IDEA: both versions were tested on THE SAME records, so their
    scores rise and fall together. If a record is easy, both get it right.
    A test that ignored this would be too quick to call a difference real.

    DeLong measures how much the two agree, and allows for it.

    Returns: the two AUROC scores, and a small table saying how much each
    one wobbles and how much they wobble together.
    """
    ground_truth = np.asarray(ground_truth)
    predictions = [np.asarray(p) for p in predictions]
    k = len(predictions)                  # how many models (always 2 here)

    positive_mask = ground_truth == 1     # the resistant records
    negative_mask = ground_truth == 0     # the susceptible ones
    m = int(positive_mask.sum())
    n = int(negative_mask.sum())

    if m < 2 or n < 2:
        raise ValueError("DeLong test requires at least two observations of each class.")

    v10 = np.empty((m, k))    # per resistant record: how well it was ranked
    v01 = np.empty((n, k))    # per susceptible record: same idea
    aucs = np.empty(k)

    for r in range(k):
        pos = predictions[r][positive_mask]
        neg = predictions[r][negative_mask]

        # Compare EVERY resistant record against EVERY susceptible one.
        difference = pos[:, None] - neg[None, :]

        # Score each comparison: 1 if the order was right, 0.5 for a tie,
        # 0 if it was backwards.
        psi = np.where(difference > 0, 1.0, np.where(difference == 0, 0.5, 0.0))

        v10[:, r] = np.mean(psi, axis=1)
        v01[:, r] = np.mean(psi, axis=0)
        aucs[r] = np.mean(v10[:, r])      # AUROC is just the overall average

    # How much those averages vary, and how much they vary together.
    s10 = np.atleast_2d(np.cov(v10, rowvar=False))
    s01 = np.atleast_2d(np.cov(v01, rowvar=False))

    return aucs, s10 / m + s01 / n


def paired_delong_test(ground_truth, pred_a, pred_b):
    """Compare two versions on the same records.

    Returns (z, p).
      z = how many "wobbles" apart the two scores are. Bigger = more
          convincing. Positive means version A is ahead.
      p = the chance of a gap this big if the two were really equally good.
          Small p = harder to explain away as luck.
    """
    aucs, covariance = delong_roc_variance(ground_truth, [pred_a, pred_b])

    difference = aucs[0] - aucs[1]

    # Spread of the DIFFERENCE. The -2*covariance term is what accounts for
    # both versions having been tested on the same records.
    variance_difference = (covariance[0, 0] + covariance[1, 1]
                           - 2.0 * covariance[0, 1])

    if variance_difference <= 0:
        # Happens when the two sets of predictions are identical.
        return np.nan, np.nan

    z_score = difference / np.sqrt(variance_difference)
    return z_score, 2.0 * stats.norm.sf(abs(z_score))    # 2x because two-sided


def holm_adjust(p_values):
    """Correct for running several tests at once.

    THE PROBLEM: run one test and a 1-in-20 fluke is unlikely. Run six, and
    at least one fluke becomes quite likely. Without correcting, you end up
    reporting noise as a discovery.

    THE FIX (Holm): sort the p-values smallest first. Multiply the smallest
    by 6, the next by 5, the next by 4, and so on. Then make sure the list
    never dips as you walk along it, and cap everything at 1.
    """
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    if n == 0:
        return p

    order = np.argsort(p)                 # positions, smallest p first

    # Smallest gets x n, next x (n-1), down to x 1.
    ranked = p[order] * (n - np.arange(n))

    # maximum.accumulate stops the list dipping; minimum caps it at 1.
    adj_sorted = np.minimum(np.maximum.accumulate(ranked), 1.0)

    adj = np.empty(n)
    adj[order] = adj_sorted               # back into the original order
    return adj


# =============================================================================
# PART 7 - RUNNING EVERYTHING
#
# main() is split into small named helpers so you can read it top to bottom.
# =============================================================================

def _print_header():
    """Print what we are about to do, so the log explains itself later."""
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

    # Print each version's size. This is the whole point of the experiment,
    # so it is worth seeing before anything runs.
    for arm in ARMS:
        probe = AblationNet(arm, input_dim=6000)
        print(f"  arm {arm:<11s} trainable parameters: {count_parameters(probe):>12,}")
        del probe
    print()


def _load_task(tag):
    """Load one task's prepared data. Returns None if the file isn't there.

    The .npz file holds six arrays, already split three ways:
      train - the model learns from these
      val   - used only to decide when to stop training
      test  - the final exam, never seen during training
    """
    npz_path = os.path.join(DATA_DIR, f"{tag}.npz")
    if not os.path.exists(npz_path):
        print(f"Skipping {tag}: {npz_path} not found. Run train_amrnet_driams_a.py first.")
        return None

    with np.load(npz_path) as data:
        return (data['X_train'].astype(np.float32), data['y_train'].reshape(-1),
                data['X_val'].astype(np.float32), data['y_val'].reshape(-1),
                data['X_test'].astype(np.float32), data['y_test'].reshape(-1))


def _run_one_seed(seed, X_train, y_train, X_val, y_val, X_test, y_test,
                  species, antibiotic, per_seed_rows):
    """Train all three versions once, with one seed. Returns their scores."""
    probs_this_seed = {}

    for arm in ARMS:
        model, best_val, best_epoch, last_epoch = train_arm(
            arm, X_train, y_train, X_val, y_val, seed)

        probs = predict_proba(model, X_test)
        probs_this_seed[arm] = probs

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

        # Free the memory before building the next version, or a 6 GB card
        # runs out partway through.
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return probs_this_seed


def _test_one_task(y_test, probs_by_seed, species, antibiotic, delong_rows):
    """Run the statistical tests for one task, on one representative seed.

    WHY THE MIDDLE SEED AND NOT THE BEST ONE:
    Reporting your best run is exactly how the earlier version of this
    study ended up with a result that would not replicate. Sorting the five
    seeds and taking the middle one avoids that by construction - the run
    tested is neither the luckiest nor the unluckiest.
    """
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


def _summarise(per_seed):
    """Average each version's scores across the seeds, and note the spread.

    The ± number is the standard deviation across seeds. If it is as big as
    the gap between versions, the gap means nothing.
    """
    grouped = per_seed.groupby(['Species', 'Antibiotic', 'Arm'], sort=False)

    summary = grouped[['AUROC', 'AP', 'F1', 'Accuracy']].agg(['mean', 'std'])
    summary.columns = [f'{metric}_{stat}' for metric, stat in summary.columns]
    summary = summary.reset_index()
    summary['N_seeds'] = grouped.size().values
    summary['Parameters'] = grouped['Parameters'].first().values

    # A ready-to-paste "0.8290 ± 0.0188" string for each metric.
    for metric in ('AUROC', 'AP', 'F1', 'Accuracy'):
        summary[f'{metric}_report'] = (
            summary[f'{metric}_mean'].map('{:.4f}'.format)
            + ' ± '
            + summary[f'{metric}_std'].map('{:.4f}'.format)
        )

    return summary


def _print_results(summary, delong):
    """Print the result tables, plus a guide to reading them."""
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


def main():
    """The whole ablation experiment, start to finish."""
    _print_header()

    per_seed_rows = []     # one row per version per seed per task
    delong_rows = []       # one row per statistical test

    # ---- Outer loop: the three species-antibiotic tasks ----
    for species, antibiotic in PAIRS:
        tag = f"{species}_{antibiotic}"

        loaded = _load_task(tag)
        if loaded is None:
            continue
        X_train, y_train, X_val, y_val, X_test, y_test = loaded

        print("=" * 78)
        print(f"{species.replace('_', ' ')} / {antibiotic}")
        print(f"  train {len(y_train)} | val {len(y_val)} | test {len(y_test)} "
              f"(test resistant {int(y_test.sum())}, susceptible {int((y_test == 0).sum())})")
        print("=" * 78)

        # probs_by_seed[seed][arm] -> test scores, in the same record order
        probs_by_seed = {}

        # ---- Inner loop: repeat the whole thing once per seed ----
        for seed in SEEDS:
            probs_by_seed[seed] = _run_one_seed(
                seed, X_train, y_train, X_val, y_val, X_test, y_test,
                species, antibiotic, per_seed_rows)

            # Save each record's score, so the tests below can be redone
            # later without retraining anything.
            pd.DataFrame({
                'Test_index': np.arange(len(y_test)),
                'True_label': y_test,
                **{f'{arm}_probability': probs_by_seed[seed][arm] for arm in ARMS},
            }).to_csv(
                os.path.join(OUTPUT_DIR, f'{tag}_predictions_seed{seed}.csv'), index=False
            )

        _test_one_task(y_test, probs_by_seed, species, antibiotic, delong_rows)

        del X_train, X_val, X_test, y_train, y_val, y_test, probs_by_seed
        gc.collect()

    if not per_seed_rows:
        print("\nNo tasks were run. Nothing written.")
        return

    # ---- Save every individual run ----
    per_seed = pd.DataFrame(per_seed_rows)
    per_seed.to_csv(os.path.join(OUTPUT_DIR, 'ablation_gate_per_seed.csv'), index=False)

    # ---- Average across seeds ----
    summary = _summarise(per_seed)
    summary.to_csv(os.path.join(OUTPUT_DIR, 'ablation_gate_summary.csv'), index=False)

    # ---- Correct the tests for having run six of them ----
    delong = pd.DataFrame(delong_rows)
    delong['Holm_p'] = holm_adjust(delong['Raw_p'].values)
    delong['Significant_0.05'] = delong['Holm_p'] < 0.05
    delong.to_csv(os.path.join(OUTPUT_DIR, 'ablation_gate_delong.csv'), index=False)

    _print_results(summary, delong)


if __name__ == '__main__':
    # Only run main() if someone typed `python ablation_gate.py`. If another
    # script imports this file, it gets the functions without the experiment
    # starting up.
    main()
