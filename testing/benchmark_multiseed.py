"""
benchmark_multiseed.py
======================

WHAT THIS SCRIPT DOES, IN ONE SENTENCE
--------------------------------------
It trains three different models on the same bacteria data, five separate
times each, and checks whether any model is really better than the others.


WHY "FIVE SEPARATE TIMES"?
--------------------------
A neural network starts with random numbers inside it. So if you train it
twice, you get two slightly different models, and two slightly different
scores.

That means ONE score tells you almost nothing. You might have got lucky.

So we train each model five times, with five different starting points
("seeds"), and look at the average. If a model is only better on one run
out of five, that was luck, not skill.

This matters a lot here: an earlier version of this study trained once,
found a "significant" result, and reported it. When we repeated it five
times, that result never came back.


THE THREE MODELS BEING COMPARED
-------------------------------
1. RandomForest      - a simple, old, reliable method. 100 decision trees.
2. MSDeepAMR_Adapted - a convolutional network from another research group.
3. AMRNet            - our model, the one the paper is about.


WHAT IT WRITES OUT
------------------
Into benchmark_results_v3/multiseed/ :

  benchmark_multiseed_per_seed.csv        every single run's scores
  benchmark_multiseed_summary.csv         averages, with spread
  benchmark_multiseed_delong_per_seed.csv the statistical tests
  benchmark_multiseed_delong_median.csv   the headline tests
  <task>_predictions_seed<n>.csv          one score per patient record


HOW TO RUN IT
-------------
    python -u benchmark_multiseed.py

Takes about 1.5 hours on a laptop GPU. Use `-u` so you see progress as it
happens instead of a frozen-looking screen.

Want a quick test first? Run one seed for two rounds:

    PowerShell:  $env:AMRNET_BENCH_SEEDS=1; $env:AMRNET_BENCH_EPOCHS=2
    Linux/Mac:   AMRNET_BENCH_SEEDS=1 AMRNET_BENCH_EPOCHS=2 python -u ...


NOTE FOR ANYONE EDITING THIS FILE
---------------------------------
benchmark_patient_grouped.py imports things from here by name:
MSDeepAMR, AMRNet, train_neural_model, predict_proba_nn, calculate_metrics,
paired_delong_test, holm_adjust, set_seed, count_parameters, DEVICE, SEEDS,
EXPECTED_PARAMS, DATA_DIR, REPO, EPOCHS, BATCH_SIZE, PATIENCE.

If you rename any of those, that script breaks. Everything else is safe
to rename.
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


# =============================================================================
# PART 1 - SETTINGS
#
# Everything you might want to change lives here, at the top, so you never
# have to hunt through the code for a number.
# =============================================================================

# --- How many times to repeat everything ---
# Seeds are just starting points for the random numbers. Seed 42 always
# produces the same "random" start, which is what makes a run repeatable.
BASE_SEED = 42
N_SEEDS = int(os.environ.get('AMRNET_BENCH_SEEDS', '5'))
SEEDS = [BASE_SEED + i for i in range(N_SEEDS)]        # -> [42, 43, 44, 45, 46]

# --- Training settings ---
EPOCHS = int(os.environ.get('AMRNET_BENCH_EPOCHS', '60'))   # max passes over the data
BATCH_SIZE = int(os.environ.get('AMRNET_BENCH_BATCH', '32'))  # records looked at together
LEARNING_RATE = 1e-3      # how big a step to take when correcting a mistake
WEIGHT_DECAY = 1e-5       # gently pulls numbers toward zero, discourages memorising
PATIENCE = 15             # stop if 15 rounds pass with no improvement
THRESHOLD = 0.5           # score above this = "we predict resistant"

# --- A safety check ---
# These are the model sizes reported in the paper. If someone edits a model
# and changes its size, the script refuses to run rather than quietly
# producing numbers that don't match the paper.
EXPECTED_PARAMS = {'MSDeepAMR_Adapted': 25_165_377, 'AMRNet': 42_432_625}

# --- Which model we are testing, and against what ---
REFERENCE_MODEL = 'AMRNet'
COMPARATORS = ['RandomForest', 'MSDeepAMR_Adapted']

# --- The three jobs: one bacterium plus one antibiotic each ---
PAIRS = [
    ('Escherichia_coli', 'Ciprofloxacin'),
    ('Klebsiella_pneumoniae', 'Ceftriaxone'),
    ('Staphylococcus_aureus', 'Oxacillin'),
]


# =============================================================================
# PART 2 - FINDING THE DATA FILES
#
# The problem: if you write "C:/my/folder/data.npz" into the code, it only
# works on your own computer. Move the project, or send it to a colleague,
# and nothing runs.
#
# The fix: this script works out where it is, then looks around for the
# data. So `python benchmark_multiseed.py` works from any folder, on any
# machine.
# =============================================================================

def _repo_root(start, markers=('requirements.txt', 'README.md', 'LICENSE'), levels=3):
    """Walk up from `start` looking for the top of the project.

    We know we have reached the top when we see a file that only ever sits
    at the top, like README.md. Give up after `levels` steps.
    """
    folder = start
    for _ in range(levels + 1):
        # Is one of the marker files sitting here? Then this is the top.
        if any(os.path.exists(os.path.join(folder, name)) for name in markers):
            return folder

        parent = os.path.dirname(folder)
        if parent == folder:       # we hit the drive root, can't go higher
            break
        folder = parent

    return start                   # found nothing, just use where we started


def _pick_dir(candidates, *required_patterns):
    """Return the first folder in the list that exists AND holds the files we need.

    `required_patterns` are things like '*.npz'. A folder only counts if it
    contains at least one file matching every pattern.
    """
    for folder in candidates:
        if not folder or not os.path.isdir(folder):
            continue
        has_everything = all(
            glob.glob(os.path.join(folder, pattern)) for pattern in required_patterns
        )
        if has_everything:
            return folder
    return None


HERE = os.path.dirname(os.path.abspath(__file__))   # folder this file sits in
REPO = _repo_root(HERE)                             # top of the project
IN_COLAB = os.path.exists('/content/drive/MyDrive') # are we on Google Colab?
ROOT = os.environ.get('AMRNET_ROOT', '/content/drive/MyDrive/TL-MALDI-AMR')

# Places the prepared data might be, best guess first.
_PROCESSED = [
    os.path.join(REPO, 'processed'),
    os.path.join(REPO, 'amrnet_data', 'processed'),
    os.path.join(REPO, 'processed_v2'),
    os.path.join(ROOT, 'processed_v2') if IN_COLAB else None,
    os.path.join(ROOT, 'processed') if IN_COLAB else None,
]
_PROCESSED_FALLBACK = (os.path.join(ROOT, 'processed_v2') if IN_COLAB
                       else os.path.join(REPO, 'processed'))

# Order of preference: what the user set by hand > a folder that really has
# the .npz files > a sensible guess.
DATA_DIR = (os.environ.get('AMRNET_SAVE_DIR')
            or _pick_dir(_PROCESSED, '*.npz')
            or _PROCESSED_FALLBACK)

# Results go in their own folder so the older single-run results survive.
OUTPUT_DIR = os.environ.get('AMRNET_BENCH_DIR') or os.path.join(
    ROOT if IN_COLAB else REPO, 'benchmark_results_v3', 'multiseed')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Use the graphics card if there is one. It is roughly ten times faster.
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def set_seed(seed=42):
    """Make the run repeatable.

    Computers don't make truly random numbers. They follow a recipe that
    only LOOKS random, and the seed is where that recipe starts. Same seed
    in, same numbers out, every time.

    We set it in four places because numpy, torch and python each keep
    their own separate random number generator.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Ask the graphics card to prefer repeatable maths over fast maths.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =============================================================================
# PART 3 - FEEDING DATA TO THE MODELS
# =============================================================================

class SpectraDataset(Dataset):
    """Wraps our numbers in the format PyTorch expects.

    PyTorch wants to ask two questions: "how many records are there?" and
    "give me record number 7". That is all these three methods answer.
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

    THE PROBLEM: only about 15-29% of our records are resistant. A lazy
    model could answer "susceptible" to everything and still be right most
    of the time. It would score well while having learned nothing.

    THE FIX: pick training records unevenly. The rarer a class is, the more
    often we pick it. Resistant records get shown repeatedly, so roughly
    half of every batch is resistant and the lazy answer stops working.

    This only affects TRAINING. Testing always uses the real mix.
    """
    y = np.asarray(y).astype(int)

    # How many of each class? e.g. [3483 susceptible, 1408 resistant]
    class_counts = np.bincount(y, minlength=2)

    # Rare class -> big weight. 1/1408 is bigger than 1/3483.
    class_weights = 1.0 / np.maximum(class_counts, 1)   # max() avoids divide-by-zero

    # Give every record the weight of its own class.
    sample_weights = class_weights[y]

    return WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.double),
        num_samples=len(sample_weights),
        replacement=True,        # a record can be picked more than once
    )


# =============================================================================
# PART 4 - THE MODELS
#
# Each spectrum is 6,000 numbers: how strong the signal was at 6,000
# different molecular weights.
#
# Each model's job: turn those 6,000 numbers into ONE number between 0 and
# 1, meaning "how likely is this bacterium to be resistant?"
#
# They just go about it in different ways.
# =============================================================================

class MSDeepAMR(nn.Module):
    """A convolutional network, from Lopez-Cortes et al. (2024).
    DOI 10.3389/fmicb.2024.1361795

    HOW IT THINKS: it slides small windows along the spectrum looking for
    shapes - a peak here, a dip there. Early layers spot simple shapes,
    later layers combine them into complicated ones. This is the same idea
    used for recognising objects in photographs.

    Each block also halves the length (AvgPool1d(2)), so the spectrum
    shrinks 6000 -> 3000 -> 1500 -> 750 -> 375 as it goes through.
    """

    def __init__(self, input_dim=6000):
        super().__init__()

        # Four blocks. Each one: look for shapes, steady the numbers,
        # throw away negatives, then halve the length.
        self.conv1 = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=17, padding=8),      # 64 shapes, wide window
            nn.BatchNorm1d(64), nn.ReLU(), nn.AvgPool1d(2))
        self.conv2 = nn.Sequential(
            nn.Conv1d(64, 128, kernel_size=9, padding=4),     # 128 shapes, narrower
            nn.BatchNorm1d(128), nn.ReLU(), nn.AvgPool1d(2))
        self.conv3 = nn.Sequential(
            nn.Conv1d(128, 256, kernel_size=5, padding=2),    # 256 shapes, narrow
            nn.BatchNorm1d(256), nn.ReLU(), nn.AvgPool1d(2))
        self.conv4 = nn.Sequential(
            nn.Conv1d(256, 256, kernel_size=5, padding=2),
            nn.BatchNorm1d(256), nn.ReLU(), nn.AvgPool1d(2))

        final_length = input_dim // 16     # halved four times: 6000 -> 375

        # Now flatten everything into one long list and decide.
        self.flatten = nn.Flatten()
        self.classifier = nn.Sequential(
            nn.Dropout(0.65),                                 # see note in AMRNet
            nn.Linear(256 * final_length, 256), nn.ReLU(),
            nn.Linear(256, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, 1))                                 # one final number

    def forward(self, x):
        """Run one batch of spectra through the network."""
        # Conv layers expect a "channels" slot. We have one channel, so we
        # add an empty one: [batch, 6000] becomes [batch, 1, 6000].
        x = x.unsqueeze(1)

        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)

        # squeeze(-1) turns [[0.3], [0.8]] into [0.3, 0.8]
        return self.classifier(self.flatten(x)).squeeze(-1)


class AMRNet(nn.Module):
    """Our model. The interesting part is the gate.

    THE GATE, EXPLAINED SIMPLY:
    Picture a music mixing desk with 6,000 volume sliders - one slider per
    position in the spectrum. Each slider sits somewhere between 0 and 1.

        slider at 1   -> that position passes through fully
        slider at 0   -> that position is silenced
        slider at 0.5 -> half gets through

    The idea was that the model would learn to turn UP the positions that
    reveal resistance and turn DOWN the rest.

    The clever bit: before setting any one slider, the gate looks at the
    WHOLE spectrum. So where slider 500 sits can depend on what is
    happening at position 3000.

    THE COST: 6,000 sliders, each connected to all 6,000 inputs, is
    6000 x 6000 = 36 million numbers. That is 85% of the entire model.

    WHAT WE FOUND: removing the gate changes nothing measurable. See
    ablation_gate.py. It is in the paper as a negative result.
    """

    def __init__(self, input_dim=6000, hidden_dims=(1024, 256, 64), dropout=0.3):
        super().__init__()

        # The gate. Sigmoid is what squashes every slider into 0..1.
        # (Named "attention" for historical reasons; it is the gate.)
        self.attention = nn.Sequential(nn.Linear(input_dim, input_dim), nn.Sigmoid())

        # The thinking part: squeeze 6000 numbers down step by step.
        # 6000 -> 1024 -> 256 -> 64
        layers = []
        previous_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(previous_dim, hidden_dim),   # the actual squeezing
                nn.BatchNorm1d(hidden_dim),            # keeps numbers a sane size
                nn.ReLU(),                             # negatives become zero
                nn.Dropout(dropout),                   # see note below
            ])
            previous_dim = hidden_dim
        self.backbone = nn.Sequential(*layers)

        # NOTE ON DROPOUT: during training it randomly switches off 30% of
        # the connections each round. It sounds destructive, but it stops
        # the model leaning on any single clue, so it has to find patterns
        # that hold up generally. It is switched off automatically when
        # testing.

        # Final step: 64 numbers -> 1 answer.
        self.classifier = nn.Linear(previous_dim, 1)

    def forward(self, x, return_attention=False):
        """Run one batch of spectra through the network.

        Set return_attention=True to also get the slider positions back.
        That is what the CARD analysis in the paper inspects.
        """
        attention_weights = self.attention(x)          # work out the 6000 sliders
        features = self.backbone(x * attention_weights)  # apply them, then think
        logits = self.classifier(features).squeeze(-1)   # one number per record

        if return_attention:
            return logits, attention_weights
        return logits


def count_parameters(model):
    """Count how many numbers inside the model get adjusted during training."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# =============================================================================
# PART 5 - TRAINING AND PREDICTING
# =============================================================================

def predict_proba_nn(model, X, batch_size=64):
    """Ask a trained model for its answers. Returns one 0..1 score per record.

    model.eval() matters. It switches off dropout and changes how
    BatchNorm behaves. Forget it and your scores come out wrong.

    torch.no_grad() tells PyTorch not to track how to improve the model.
    We are only asking questions here, not teaching, so this saves memory.
    """
    model.eval()

    # Labels are irrelevant when predicting, so we pass zeros as a filler.
    loader = DataLoader(SpectraDataset(X, np.zeros(len(X))),
                        batch_size=batch_size, shuffle=False)

    probabilities = []
    with torch.no_grad():
        for xb, _ in loader:
            # The model returns raw numbers of any size ("logits").
            # sigmoid squashes them into 0..1 so they read as probabilities.
            probs = torch.sigmoid(model(xb.to(DEVICE)))
            probabilities.append(probs.cpu().numpy().reshape(-1))

    return np.concatenate(probabilities)


def train_neural_model(model, X_train, y_train, X_val, y_val, label):
    """Teach the model, and hand back the best version of it.

    THE TRAINING LOOP, IN PLAIN WORDS:
      1. Show the model a batch of spectra.
      2. It guesses.
      3. Compare each guess with the real answer.
      4. Nudge every number inside the model so the guess would have been
         slightly better.
      5. Repeat with the next batch.

    One full pass over all the training data is called an epoch.

    WHY WE KEEP A "BEST" COPY:
    Models improve for a while, then start memorising the training data
    instead of learning. After that point they get WORSE at new records
    while still looking better on old ones.

    So after every epoch we test on records the model is not learning
    from (the validation set), and keep a snapshot of whichever version
    scored best. If 15 epochs pass with no improvement, we stop early and
    return to that best snapshot.

    Returns: (model, best validation score, which epoch was best, last epoch run)
    """
    train_dataset = SpectraDataset(X_train, y_train)
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=get_weighted_sampler(y_train),   # show resistant records more often
        # A final batch with exactly one record crashes BatchNorm, because
        # you cannot measure spread from a single value. Drop it if so.
        drop_last=(len(train_dataset) % BATCH_SIZE == 1),
    )

    # How wrong a guess is. "WithLogits" = it does the sigmoid itself,
    # which is more numerically stable than doing it separately.
    criterion = nn.BCEWithLogitsLoss()

    # Adam decides how big a nudge each number gets.
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE,
                                 weight_decay=WEIGHT_DECAY)

    best_auroc = -np.inf
    best_state = None
    best_epoch = 0
    no_improvement = 0
    last_epoch = 0

    for epoch in range(EPOCHS):
        last_epoch = epoch + 1

        # ---- teach ----
        model.train()                       # dropout and BatchNorm go to learning mode
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)

            optimizer.zero_grad()           # forget the previous batch's corrections
            loss = criterion(model(xb), yb) # guess, then measure how wrong
            loss.backward()                 # work out who to blame, layer by layer
            optimizer.step()                # apply the corrections

        # ---- check progress on records it is NOT learning from ----
        val_auroc = roc_auc_score(y_val, predict_proba_nn(model, X_val))

        if val_auroc > best_auroc:
            best_auroc = val_auroc
            best_epoch = epoch + 1
            no_improvement = 0

            # .clone() is essential. Without it we would store a pointer to
            # the live weights, and our "best" snapshot would keep changing
            # as training continued.
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        else:
            no_improvement += 1
            if no_improvement >= PATIENCE:
                break                       # stopped improving, give up early

    if best_state is None:
        raise RuntimeError(f"No checkpoint recorded for {label}.")

    model.load_state_dict(best_state)       # rewind to the best version
    return model, best_auroc, best_epoch, last_epoch


def calculate_metrics(y_true, probabilities):
    """Score a model six different ways. Each answers a different question.

      AUROC     - if you pick one resistant and one susceptible record at
                  random, how often does the resistant one score higher?
                  0.5 is coin-flipping, 1.0 is perfect. Cut-off not used.
      Avg prec  - like AUROC but honest when resistance is rare, which it
                  is here. Usually the number to trust.
      F1        - balances "how many flags were right" against "how many
                  resistant cases did we catch".
      Accuracy  - how many decisions were right. MISLEADING when resistance
                  is rare: say "susceptible" always and you score 85%.
      Precision - of the records we flagged, how many really were resistant?
      Recall    - of the resistant records, how many did we catch?

    The last four need a cut-off to turn a score into a yes/no decision.
    We use 0.5. Section V.4 of the paper shows 0.5 is the wrong choice on
    all three tasks, so these four understate every model.
    """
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
    """Check the data looks right before we waste an hour training on it.

    Better to fail in one second with a clear message than to train all
    night and get nonsense.
    """
    if X.ndim != 2 or X.shape[1] != 6000:
        raise ValueError(f"{split_name}: expected 6000 features, received {X.shape}")
    if len(X) != len(y):
        raise ValueError(f"{split_name}: X and y length mismatch.")
    if not np.isfinite(X).all():
        raise ValueError(f"{split_name}: NaN or Inf detected.")
    if set(np.unique(y)) != {0, 1}:
        raise ValueError(f"{split_name}: invalid or missing classes.")


# =============================================================================
# PART 6 - THE STATISTICS
#
# Model A scored 0.85 and model B scored 0.83. Is A actually better, or did
# it just get a friendly test set? That is what this part answers.
# =============================================================================

def delong_roc_variance(ground_truth, predictions):
    """The maths behind the DeLong test.

    THE IDEA: both models were tested on THE SAME records. So their scores
    rise and fall together - if a record is easy, both get it right. A test
    that ignored this would be too quick to call a difference real.

    DeLong handles that by measuring how much the two models agree
    (the covariance), and allowing for it.

    Returns: the two AUROC scores, and a small table describing how much
    each one wobbles and how much they wobble together.
    """
    ground_truth = np.asarray(ground_truth)
    predictions = [np.asarray(p) for p in predictions]
    k = len(predictions)                     # how many models (always 2 here)

    positive_mask = ground_truth == 1        # the resistant records
    negative_mask = ground_truth == 0        # the susceptible ones
    m = int(positive_mask.sum())
    n = int(negative_mask.sum())

    if m < 2 or n < 2:
        raise ValueError("DeLong test requires at least two observations of each class.")

    v10 = np.empty((m, k))   # per resistant record: how well it was ranked
    v01 = np.empty((n, k))   # per susceptible record: same idea
    aucs = np.empty(k)

    for r in range(k):
        pos = predictions[r][positive_mask]
        neg = predictions[r][negative_mask]

        # Compare EVERY resistant record against EVERY susceptible one.
        difference = pos[:, None] - neg[None, :]

        # Score each comparison: 1 if the model got the order right,
        # 0.5 for a tie, 0 if it got it backwards.
        psi = np.where(difference > 0, 1.0, np.where(difference == 0, 0.5, 0.0))

        v10[:, r] = np.mean(psi, axis=1)     # average per resistant record
        v01[:, r] = np.mean(psi, axis=0)     # average per susceptible record
        aucs[r] = np.mean(v10[:, r])         # AUROC is just the overall average

    # How much these averages vary, and how much they vary together.
    s10 = np.atleast_2d(np.cov(v10, rowvar=False))
    s01 = np.atleast_2d(np.cov(v01, rowvar=False))

    return aucs, s10 / m + s01 / n


def paired_delong_test(ground_truth, pred_a, pred_b):
    """Compare two models on the same records.

    Returns (z, p).
      z = how many "wobbles" apart the two scores are. Bigger = more
          convincing. Positive means model A is ahead.
      p = the chance of seeing a gap this big if the models were really
          equally good. Small p = harder to explain away as luck.
    """
    aucs, covariance = delong_roc_variance(ground_truth, [pred_a, pred_b])

    difference = aucs[0] - aucs[1]

    # Spread of the DIFFERENCE. The -2*covariance term is what accounts
    # for the two models having been tested on the same records.
    variance_difference = (covariance[0, 0] + covariance[1, 1]
                           - 2.0 * covariance[0, 1])

    if variance_difference <= 0:
        # Happens when the two sets of predictions are identical.
        return np.nan, np.nan

    z_score = difference / np.sqrt(variance_difference)
    return z_score, 2.0 * stats.norm.sf(abs(z_score))   # 2x because two-sided


def holm_adjust(p_values):
    """Correct for running several tests at once.

    THE PROBLEM: run one test and a 1-in-20 fluke is unlikely. Run six, and
    getting at least one fluke becomes quite likely. Without correcting,
    you end up reporting noise as a discovery.

    THE FIX (Holm): sort the p-values smallest first. Multiply the smallest
    by 6, the next by 5, the next by 4, and so on. Then make sure the list
    never goes down as you walk along it, and cap everything at 1.

    This is the same procedure the paper describes, done in code instead
    of by hand.
    """
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    if n == 0:
        return p

    order = np.argsort(p)                    # positions, smallest p first

    # Smallest gets x n, next x (n-1), and so on down to x 1.
    ranked = p[order] * (n - np.arange(n))

    # maximum.accumulate stops the list from dipping; minimum caps it at 1.
    adj_sorted = np.minimum(np.maximum.accumulate(ranked), 1.0)

    # Put the adjusted values back in the original order.
    adj = np.empty(n)
    adj[order] = adj_sorted
    return adj


# =============================================================================
# PART 7 - RUNNING EVERYTHING
#
# main() is split into small named helpers so you can read it top to bottom
# without losing your place.
# =============================================================================

def _print_header():
    """Print what we are about to do, so the log explains itself later."""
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


def _check_model_sizes():
    """Refuse to run if a model has been edited since the paper was written.

    If someone changes a layer, the results stop being comparable with the
    published table. Far better to stop now with an explanation than to
    produce numbers nobody can reconcile later.
    """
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


def _load_task(tag):
    """Load one task's prepared data. Returns None if the file isn't there.

    The .npz file is a box holding six arrays, already split three ways by
    train_amrnet_driams_a.py:
        train - the model learns from these
        val   - used only to decide when to stop training
        test  - the final exam, never seen during training
    """
    npz_path = os.path.join(DATA_DIR, f"{tag}.npz")
    if not os.path.exists(npz_path):
        print(f"Skipping {tag}: {npz_path} not found. "
              f"Run train_amrnet_driams_a.py first.")
        return None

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

    return X_train, y_train, X_val, y_val, X_test, y_test


def _train_all_three(seed, X_train, y_train, X_val, y_val, X_test, y_test,
                     species, antibiotic, per_seed_rows):
    """Train all three models once, with one seed. Returns their test scores.

    Note set_seed() is called before EACH model. That way every model
    starts from the same random state, so any difference between them is
    the architecture, not luck of the draw.
    """
    probs = {}

    # ---- Model 1: random forest (no training loop, scikit-learn does it) ----
    set_seed(seed)
    rf = RandomForestClassifier(n_estimators=100,
                                class_weight='balanced',   # its own fix for rare classes
                                random_state=seed,
                                n_jobs=-1)                 # use all CPU cores
    rf.fit(X_train, y_train)
    probs['RandomForest'] = rf.predict_proba(X_test)[:, 1]   # column 1 = "resistant"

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
    gc.collect()        # a forest of 100 trees on 6000 features is large

    # ---- Models 2 and 3: the neural networks ----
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

        # Free the memory before building the next model, or a 6 GB card
        # runs out partway through.
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return probs


def _compare_models(y_test, probs, species, antibiotic, seed, delong_rows):
    """Run the statistical tests for one seed: AMRNet against each baseline."""
    for comparator in COMPARATORS:
        z, p = paired_delong_test(y_test, probs[REFERENCE_MODEL], probs[comparator])

        auroc_ref = roc_auc_score(y_test, probs[REFERENCE_MODEL])
        auroc_cmp = roc_auc_score(y_test, probs[comparator])

        delong_rows.append({
            'Species': species.replace('_', ' '), 'Antibiotic': antibiotic,
            'Seed': seed, 'Reference': REFERENCE_MODEL,
            'Comparator': comparator,
            'AUROC_reference': auroc_ref,
            'AUROC_comparator': auroc_cmp,
            'Delta_AUROC': auroc_ref - auroc_cmp,
            'z': z, 'Raw_p': p})


def _summarise(per_seed):
    """Average each model's scores across the seeds, and note the spread.

    The ± number is the standard deviation across seeds. A big one means
    the model's score depends heavily on where it started, which is itself
    worth knowing.
    """
    metric_cols = ['AUROC', 'Average_Precision', 'F1', 'Accuracy',
                   'Precision', 'Recall']

    grouped = per_seed.groupby(['Species', 'Antibiotic', 'Model'], sort=False)
    summary = grouped[metric_cols].agg(['mean', 'std'])
    summary.columns = [f'{metric}_{stat}' for metric, stat in summary.columns]
    summary = summary.reset_index()
    summary['N_seeds'] = grouped.size().values

    # A ready-to-paste "0.8326 ± 0.0081" string for each metric.
    for metric in metric_cols:
        summary[f'{metric}_report'] = (
            summary[f'{metric}_mean'].map('{:.4f}'.format) + ' ± '
            + summary[f'{metric}_std'].map('{:.4f}'.format))

    return summary


def _pick_median_seed_tests(per_seed, delong):
    """Pick one representative run per task - the middle one, not the best.

    Reporting your best run is how the earlier version of this study ended
    up with a result that would not replicate. Sorting the five seeds and
    taking the middle one avoids that by construction.
    """
    headline = []

    for (species, antibiotic), sub in per_seed[
            per_seed.Model == REFERENCE_MODEL].groupby(
            ['Species', 'Antibiotic'], sort=False):

        ordered = sub.sort_values('AUROC')['Seed'].tolist()
        median_seed = ordered[len(ordered) // 2]       # the middle of the five

        hit = delong[(delong.Species == species)
                     & (delong.Antibiotic == antibiotic)
                     & (delong.Seed == median_seed)]
        headline.append(hit)

    headline = pd.concat(headline, ignore_index=True)
    headline['Holm_p'] = holm_adjust(headline['Raw_p'].values)
    headline['Significant_0.05'] = headline['Holm_p'] < 0.05
    return headline


def _print_results(summary, delong, headline):
    """Print the three result tables, plus a guide to reading them."""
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


def main():
    """The whole benchmark, start to finish."""
    _print_header()
    _check_model_sizes()

    per_seed_rows = []     # one row per model per seed per task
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
              f"(test resistant {int(y_test.sum())}, "
              f"susceptible {int((y_test == 0).sum())})")
        print("=" * 78)

        # ---- Inner loop: repeat the whole thing once per seed ----
        for seed in SEEDS:
            probs = _train_all_three(
                seed, X_train, y_train, X_val, y_val, X_test, y_test,
                species, antibiotic, per_seed_rows)

            # Save every record's score, so later analysis needs no retraining.
            pd.DataFrame({
                'Test_Index': np.arange(len(y_test)),
                'True_Label': y_test,
                'RF_Probability': probs['RandomForest'],
                'MSDeepAMR_Probability': probs['MSDeepAMR_Adapted'],
                'AMRNet_Probability': probs['AMRNet'],
            }).to_csv(os.path.join(OUTPUT_DIR, f'{tag}_predictions_seed{seed}.csv'),
                      index=False)

            _compare_models(y_test, probs, species, antibiotic, seed, delong_rows)
            print()

        del X_train, X_val, X_test, y_train, y_val, y_test
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not per_seed_rows:
        print("\nNo tasks were run. Nothing written.")
        return

    # ---- Save every individual run ----
    per_seed = pd.DataFrame(per_seed_rows)
    per_seed.to_csv(os.path.join(OUTPUT_DIR, 'benchmark_multiseed_per_seed.csv'),
                    index=False)

    # ---- Average across seeds ----
    summary = _summarise(per_seed)
    summary.to_csv(os.path.join(OUTPUT_DIR, 'benchmark_multiseed_summary.csv'),
                   index=False)

    # ---- Correct the tests, WITHIN each seed (six tests per seed) ----
    delong = pd.DataFrame(delong_rows)
    delong['Holm_p'] = np.nan
    for seed, idx in delong.groupby('Seed', sort=False).groups.items():
        delong.loc[idx, 'Holm_p'] = holm_adjust(delong.loc[idx, 'Raw_p'].values)
    delong['Significant_0.05'] = delong['Holm_p'] < 0.05
    delong = delong.sort_values(['Species', 'Comparator', 'Seed'])
    delong.to_csv(os.path.join(OUTPUT_DIR, 'benchmark_multiseed_delong_per_seed.csv'),
                  index=False)

    # ---- The headline table, from one representative seed per task ----
    headline = _pick_median_seed_tests(per_seed, delong)
    headline.to_csv(
        os.path.join(OUTPUT_DIR, 'benchmark_multiseed_delong_median.csv'), index=False)

    _print_results(summary, delong, headline)


if __name__ == '__main__':
    # This line means: only run main() if someone typed
    # `python benchmark_multiseed.py`. If another script imports this file,
    # it gets the functions without the benchmark starting up.
    main()
