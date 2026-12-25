# ================================================================
# AMRNet — Comparative Benchmarking
# Random Forest vs MSDeepAMR Adaptation vs AMRNet
# ================================================================

import os
import gc
import random
import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from torch.utils.data import (
    Dataset,
    DataLoader,
    WeightedRandomSampler
)

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    accuracy_score,
    precision_score,
    recall_score
)

from scipy import stats

# ================================================================
# 1. Mount Google Drive
# ================================================================

from google.colab import drive

drive.mount('/content/drive')

# ================================================================
# 2. Configuration
# ================================================================

SEED = 42

ROOT = '/content/drive/MyDrive/TL-MALDI-AMR'

DATA_DIR = os.path.join(ROOT, 'processed_v2')

OUTPUT_DIR = os.path.join(
    ROOT,
    'benchmark_results_v3'
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

DEVICE = torch.device(
    'cuda' if torch.cuda.is_available() else 'cpu'
)

print("Using device:", DEVICE)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(SEED)


PAIRS = [
    ('Escherichia_coli', 'Ciprofloxacin'),
    ('Klebsiella_pneumoniae', 'Ceftriaxone'),
    ('Staphylococcus_aureus', 'Oxacillin')
]

# Shared neural-network benchmarking configuration

EPOCHS = 60
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5
PATIENCE = 15

# ================================================================
# 3. Dataset Class
# ================================================================

class SpectraDataset(Dataset):

    def __init__(self, X, y):

        self.X = torch.tensor(
            X,
            dtype=torch.float32
        )

        self.y = torch.tensor(
            y,
            dtype=torch.float32
        )

    def __len__(self):

        return len(self.y)

    def __getitem__(self, idx):

        return self.X[idx], self.y[idx]


# ================================================================
# 4. Weighted Random Sampler
# ================================================================

def get_weighted_sampler(y):

    y = np.asarray(y).astype(int)

    class_counts = np.bincount(
        y,
        minlength=2
    )

    class_weights = 1.0 / np.maximum(
        class_counts,
        1
    )

    sample_weights = class_weights[y]

    sampler = WeightedRandomSampler(
        weights=torch.tensor(
            sample_weights,
            dtype=torch.double
        ),
        num_samples=len(sample_weights),
        replacement=True
    )

    return sampler


# ================================================================
# 5. MSDeepAMR — 1D CNN Adaptation
# Reference: López-Cortés et al. (2024)
# DOI: 10.3389/fmicb.2024.1361795
# ================================================================

class MSDeepAMR(nn.Module):

    def __init__(self, input_dim=6000):

        super().__init__()

        # Convolution Block 1

        self.conv1 = nn.Sequential(

            nn.Conv1d(
                in_channels=1,
                out_channels=64,
                kernel_size=17,
                padding=8
            ),

            nn.BatchNorm1d(64),

            nn.ReLU(),

            nn.AvgPool1d(kernel_size=2)
        )

        # Convolution Block 2

        self.conv2 = nn.Sequential(

            nn.Conv1d(
                in_channels=64,
                out_channels=128,
                kernel_size=9,
                padding=4
            ),

            nn.BatchNorm1d(128),

            nn.ReLU(),

            nn.AvgPool1d(kernel_size=2)
        )

        # Convolution Block 3

        self.conv3 = nn.Sequential(

            nn.Conv1d(
                in_channels=128,
                out_channels=256,
                kernel_size=5,
                padding=2
            ),

            nn.BatchNorm1d(256),

            nn.ReLU(),

            nn.AvgPool1d(kernel_size=2)
        )

        # Convolution Block 4

        self.conv4 = nn.Sequential(

            nn.Conv1d(
                in_channels=256,
                out_channels=256,
                kernel_size=5,
                padding=2
            ),

            nn.BatchNorm1d(256),

            nn.ReLU(),

            nn.AvgPool1d(kernel_size=2)
        )

        # Four pooling layers

        final_length = input_dim // 16

        self.flatten = nn.Flatten()

        # Fully Connected Classification Layers

        self.classifier = nn.Sequential(

            nn.Dropout(0.65),

            nn.Linear(
                256 * final_length,
                256
            ),

            nn.ReLU(),

            nn.Linear(256, 64),

            nn.ReLU(),

            nn.Linear(64, 64),

            nn.ReLU(),

            nn.Linear(64, 1)
        )

    def forward(self, x):

        # [Batch, 6000] -> [Batch, 1, 6000]

        x = x.unsqueeze(1)

        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)

        x = self.flatten(x)

        logits = self.classifier(x)

        return logits.squeeze(-1)


# ================================================================
# 6. AMRNet — Proposed Attention-Based Architecture
# ================================================================

class AMRNet(nn.Module):

    def __init__(
        self,
        input_dim=6000,
        hidden_dims=(1024, 256, 64),
        dropout=0.3
    ):

        super().__init__()

        # Input-dependent attention gate

        self.attention = nn.Sequential(

            nn.Linear(
                input_dim,
                input_dim
            ),

            nn.Sigmoid()
        )

        layers = []

        previous_dim = input_dim

        for hidden_dim in hidden_dims:

            layers.extend([

                nn.Linear(
                    previous_dim,
                    hidden_dim
                ),

                nn.BatchNorm1d(hidden_dim),

                nn.ReLU(),

                nn.Dropout(dropout)

            ])

            previous_dim = hidden_dim

        self.backbone = nn.Sequential(
            *layers
        )

        self.classifier = nn.Linear(
            previous_dim,
            1
        )

    def forward(self, x, return_attention=False):

        attention_weights = self.attention(x)

        weighted_input = x * attention_weights

        features = self.backbone(weighted_input)

        logits = self.classifier(
            features
        ).squeeze(-1)

        if return_attention:

            return logits, attention_weights

        return logits


# ================================================================
# 7. Count Trainable Parameters
# ================================================================

def count_parameters(model):

    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )


# ================================================================
# 8. Neural Network Prediction
# ================================================================

def predict_proba_nn(model, X, batch_size=64):

    model.eval()

    dataset = SpectraDataset(
        X,
        np.zeros(len(X))
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False
    )

    probabilities = []

    with torch.no_grad():

        for xb, _ in loader:

            xb = xb.to(DEVICE)

            logits = model(xb)

            probs = torch.sigmoid(logits)

            probabilities.append(
                probs.cpu().numpy().reshape(-1)
            )

    return np.concatenate(probabilities)


# ================================================================
# 9. Neural Network Training
# ================================================================

def train_neural_model(
    model,
    X_train,
    y_train,
    X_val,
    y_val,
    model_name,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    lr=LEARNING_RATE,
    patience=PATIENCE
):

    sampler = get_weighted_sampler(
        y_train
    )

    train_dataset = SpectraDataset(
        X_train,
        y_train
    )

    train_loader = DataLoader(

        train_dataset,

        batch_size=batch_size,

        sampler=sampler,

        drop_last=(
            len(train_dataset) % batch_size == 1
        )
    )

    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(

        model.parameters(),

        lr=lr,

        weight_decay=WEIGHT_DECAY
    )

    best_auroc = -np.inf

    best_state = None

    best_epoch = 0

    no_improvement = 0

    history = []

    for epoch in range(epochs):

        model.train()

        running_loss = 0.0

        total_samples = 0

        for xb, yb in train_loader:

            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)

            optimizer.zero_grad()

            logits = model(xb)

            loss = criterion(
                logits,
                yb
            )

            loss.backward()

            optimizer.step()

            running_loss += (
                loss.item() * len(xb)
            )

            total_samples += len(xb)

        train_loss = running_loss / total_samples

        # Validation

        val_probs = predict_proba_nn(
            model,
            X_val
        )

        val_auroc = roc_auc_score(
            y_val,
            val_probs
        )

        val_ap = average_precision_score(
            y_val,
            val_probs
        )

        history.append({

            'Epoch': epoch + 1,

            'Training_Loss': train_loss,

            'Validation_AUROC': val_auroc,

            'Validation_AP': val_ap
        })

        print(
            f"{model_name} | "
            f"Epoch {epoch+1:02d}/{epochs} | "
            f"Loss: {train_loss:.4f} | "
            f"Val AUROC: {val_auroc:.4f} | "
            f"Val AP: {val_ap:.4f}"
        )

        # Save independent copy of best checkpoint

        if val_auroc > best_auroc:

            best_auroc = val_auroc

            best_epoch = epoch + 1

            best_state = {

                key: value.detach().cpu().clone()

                for key, value
                in model.state_dict().items()
            }

            no_improvement = 0

        else:

            no_improvement += 1

            if no_improvement >= patience:

                print(
                    f"Early stopping at epoch "
                    f"{epoch+1}"
                )

                break

    if best_state is None:

        raise RuntimeError(
            "No valid model checkpoint obtained."
        )

    model.load_state_dict(best_state)

    print(
        f"\nBest epoch: {best_epoch}"
    )

    print(
        f"Best validation AUROC: "
        f"{best_auroc:.4f}\n"
    )

    return model, pd.DataFrame(history)


# ================================================================
# 10. Evaluation Metrics
# ================================================================

def calculate_metrics(y_true, probabilities):

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    return {

        'AUROC': roc_auc_score(
            y_true,
            probabilities
        ),

        'Average_Precision': average_precision_score(
            y_true,
            probabilities
        ),

        'F1': f1_score(
            y_true,
            predictions,
            zero_division=0
        ),

        'Accuracy': accuracy_score(
            y_true,
            predictions
        ),

        'Precision': precision_score(
            y_true,
            predictions,
            zero_division=0
        ),

        'Recall': recall_score(
            y_true,
            predictions,
            zero_division=0
        )
    }


# ================================================================
# 11. Paired DeLong Statistical Test
# ================================================================

def delong_roc_variance(
    ground_truth,
    predictions
):

    ground_truth = np.asarray(
        ground_truth
    )

    predictions = [
        np.asarray(p)
        for p in predictions
    ]

    k = len(predictions)

    positive_mask = ground_truth == 1

    negative_mask = ground_truth == 0

    m = int(positive_mask.sum())

    n = int(negative_mask.sum())

    if m < 2 or n < 2:

        raise ValueError(
            "DeLong test requires at least "
            "two observations of each class."
        )

    v10 = np.empty((m, k))

    v01 = np.empty((n, k))

    aucs = np.empty(k)

    for r in range(k):

        positive_scores = predictions[r][
            positive_mask
        ]

        negative_scores = predictions[r][
            negative_mask
        ]

        difference = (

            positive_scores[:, None]

            - negative_scores[None, :]
        )

        psi = np.where(

            difference > 0,

            1.0,

            np.where(
                difference == 0,
                0.5,
                0.0
            )
        )

        v10[:, r] = np.mean(
            psi,
            axis=1
        )

        v01[:, r] = np.mean(
            psi,
            axis=0
        )

        aucs[r] = np.mean(
            v10[:, r]
        )

    s10 = np.atleast_2d(
        np.cov(v10, rowvar=False)
    )

    s01 = np.atleast_2d(
        np.cov(v01, rowvar=False)
    )

    covariance = (

        s10 / m

        + s01 / n
    )

    return aucs, covariance


def paired_delong_test(
    ground_truth,
    pred_a,
    pred_b
):

    aucs, covariance = delong_roc_variance(

        ground_truth,

        [pred_a, pred_b]
    )

    difference = aucs[0] - aucs[1]

    variance_difference = (

        covariance[0, 0]

        + covariance[1, 1]

        - 2.0 * covariance[0, 1]
    )

    if variance_difference <= 0:

        return np.nan, np.nan

    z_score = difference / np.sqrt(
        variance_difference
    )

    p_value = 2.0 * stats.norm.sf(
        abs(z_score)
    )

    return z_score, p_value


# ================================================================
# 12. Dataset Validation
# ================================================================

def validate_dataset(X, y, split_name):

    if X.ndim != 2 or X.shape[1] != 6000:

        raise ValueError(

            f"{split_name}: Expected 6000 features, "
            f"received {X.shape}"
        )

    if len(X) != len(y):

        raise ValueError(
            f"{split_name}: X and y length mismatch."
        )

    if not np.isfinite(X).all():

        raise ValueError(
            f"{split_name}: NaN or Inf detected."
        )

    if set(np.unique(y)) != {0, 1}:

        raise ValueError(
            f"{split_name}: Invalid or missing classes."
        )


# ================================================================
# 13. Benchmark Execution
# ================================================================

benchmark_rows = []

detailed_rows = []

for species, antibiotic in PAIRS:

    tag = f"{species}_{antibiotic}"

    npz_path = os.path.join(

        DATA_DIR,

        f"{tag}.npz"
    )

    print("\n" + "=" * 80)

    print(
        f"BENCHMARKING: "
        f"{species.replace('_', ' ')} / "
        f"{antibiotic}"
    )

    print("=" * 80)

    if not os.path.exists(npz_path):

        raise FileNotFoundError(

            f"Dataset missing: {npz_path}"
        )

    # Load identical partitions for all models

    with np.load(npz_path) as data:

        X_train = data['X_train'].astype(
            np.float32
        )

        X_val = data['X_val'].astype(
            np.float32
        )

        X_test = data['X_test'].astype(
            np.float32
        )

        y_train = data['y_train'].reshape(-1)

        y_val = data['y_val'].reshape(-1)

        y_test = data['y_test'].reshape(-1)

    validate_dataset(
        X_train,
        y_train,
        "Train"
    )

    validate_dataset(
        X_val,
        y_val,
        "Validation"
    )

    validate_dataset(
        X_test,
        y_test,
        "Test"
    )

    print("Training samples:", len(y_train))

    print("Validation samples:", len(y_val))

    print("Testing samples:", len(y_test))

    print("Input features:", X_train.shape[1])

    print("Test resistant:", int(y_test.sum()))

    print(
        "Test susceptible:",
        int((y_test == 0).sum())
    )

    predictions = {}

    # ============================================================
    # Model 1: Random Forest
    # ============================================================

    print("\nTraining Random Forest...")

    set_seed(SEED)

    rf = RandomForestClassifier(

        n_estimators=100,

        class_weight='balanced',

        random_state=SEED,

        n_jobs=-1
    )

    rf.fit(
        X_train,
        y_train
    )

    predictions['RandomForest'] = (

        rf.predict_proba(X_test)[:, 1]
    )

    rf_metrics = calculate_metrics(

        y_test,

        predictions['RandomForest']
    )

    print("\nRandom Forest Results:")

    for key, value in rf_metrics.items():

        print(f"{key}: {value:.4f}")

    del rf

    gc.collect()

    # ============================================================
    # Model 2 and 3: MSDeepAMR and AMRNet
    # ============================================================

    neural_models = [

        ('MSDeepAMR_Adapted', MSDeepAMR),

        ('AMRNet', AMRNet)
    ]

    for model_name, model_class in neural_models:

        print("\n" + "-" * 70)

        print(f"Training {model_name}")

        print("-" * 70)

        set_seed(SEED)

        model = model_class(

            input_dim=X_train.shape[1]

        ).to(DEVICE)

        print(
            f"Trainable parameters: "
            f"{count_parameters(model):,}"
        )

        model, history = train_neural_model(

            model=model,

            X_train=X_train,

            y_train=y_train,

            X_val=X_val,

            y_val=y_val,

            model_name=model_name
        )

        # Evaluate held-out test partition

        probabilities = predict_proba_nn(

            model,

            X_test
        )

        predictions[model_name] = probabilities

        metrics = calculate_metrics(

            y_test,

            probabilities
        )

        print(f"\n{model_name} Test Results:")

        for key, value in metrics.items():

            print(f"{key}: {value:.4f}")

        # Save training history

        history.to_csv(

            os.path.join(

                OUTPUT_DIR,

                f"{tag}_{model_name}_history.csv"
            ),

            index=False
        )

        # Release GPU memory

        del model

        gc.collect()

        if torch.cuda.is_available():

            torch.cuda.empty_cache()

    # ============================================================
    # Store Detailed Results
    # ============================================================

    for model_name, probs in predictions.items():

        metrics = calculate_metrics(

            y_test,

            probs
        )

        detailed_rows.append({

            'Species': species.replace('_', ' '),

            'Antibiotic': antibiotic,

            'Model': model_name,

            'Test_Samples': len(y_test),

            'Resistant': int(y_test.sum()),

            'Susceptible': int(
                (y_test == 0).sum()
            ),

            **metrics
        })

    # ============================================================
    # Paired DeLong Tests
    # ============================================================

    z_rf, p_rf = paired_delong_test(

        y_test,

        predictions['AMRNet'],

        predictions['RandomForest']
    )

    z_msdeep, p_msdeep = paired_delong_test(

        y_test,

        predictions['AMRNet'],

        predictions['MSDeepAMR_Adapted']
    )

    auc_rf = roc_auc_score(

        y_test,

        predictions['RandomForest']
    )

    auc_msdeep = roc_auc_score(

        y_test,

        predictions['MSDeepAMR_Adapted']
    )

    auc_amrnet = roc_auc_score(

        y_test,

        predictions['AMRNet']
    )

    # ============================================================
    # Print Comparison
    # ============================================================

    print("\n" + "=" * 80)

    print("FINAL COHORT COMPARISON")

    print("=" * 80)

    print(
        f"Random Forest AUROC: "
        f"{auc_rf:.4f}"
    )

    print(
        f"MSDeepAMR Adapted AUROC: "
        f"{auc_msdeep:.4f}"
    )

    print(
        f"AMRNet AUROC: "
        f"{auc_amrnet:.4f}"
    )

    print(
        f"\nDeLong AMRNet vs RF: "
        f"z={z_rf:.4f}, p={p_rf:.6e}"
    )

    print(
        f"DeLong AMRNet vs MSDeepAMR: "
        f"z={z_msdeep:.4f}, p={p_msdeep:.6e}"
    )

    # ============================================================
    # Save Comparison Row
    # ============================================================

    benchmark_rows.append({

        'Species': species.replace('_', ' '),

        'Antibiotic': antibiotic,

        'RandomForest_AUROC': auc_rf,

        'MSDeepAMR_Adapted_AUROC': auc_msdeep,

        'AMRNet_AUROC': auc_amrnet,

        'Delta_AUROC_vs_RF': (
            auc_amrnet - auc_rf
        ),

        'Delta_AUROC_vs_MSDeepAMR': (
            auc_amrnet - auc_msdeep
        ),

        'DeLong_Z_vs_RF': z_rf,

        'DeLong_P_vs_RF': p_rf,

        'DeLong_Z_vs_MSDeepAMR': z_msdeep,

        'DeLong_P_vs_MSDeepAMR': p_msdeep
    })

    # ============================================================
    # Save Individual Predictions
    # ============================================================

    prediction_df = pd.DataFrame({

        'Test_Index': np.arange(len(y_test)),

        'True_Label': y_test,

        'RF_Probability': predictions[
            'RandomForest'
        ],

        'MSDeepAMR_Probability': predictions[
            'MSDeepAMR_Adapted'
        ],

        'AMRNet_Probability': predictions[
            'AMRNet'
        ]
    })

    prediction_df.to_csv(

        os.path.join(

            OUTPUT_DIR,

            f"{tag}_predictions.csv"
        ),

        index=False
    )

    # Save progress after each cohort

    pd.DataFrame(benchmark_rows).to_csv(

        os.path.join(

            OUTPUT_DIR,

            'benchmark_summary.csv'
        ),

        index=False
    )

    pd.DataFrame(detailed_rows).to_csv(

        os.path.join(

            OUTPUT_DIR,

            'detailed_metrics.csv'
        ),

        index=False
    )

    del X_train, X_val, X_test

    del y_train, y_val, y_test

    del predictions

    gc.collect()

    if torch.cuda.is_available():

        torch.cuda.empty_cache()


# ================================================================
# 14. Final Benchmark Results
# ================================================================

benchmark_df = pd.DataFrame(
    benchmark_rows
)

detailed_df = pd.DataFrame(
    detailed_rows
)

print("\n" + "=" * 100)

print(
    "TABLE V: COMPARATIVE BENCHMARK "
    "AND PAIRED DELONG TESTS"
)

print("=" * 100)

print(

    benchmark_df.round(6).to_string(
        index=False
    )
)

print("\n" + "=" * 100)

print("DETAILED PERFORMANCE METRICS")

print("=" * 100)

print(

    detailed_df.round(4).to_string(
        index=False
    )
)

print("\n" + "=" * 100)

print("BENCHMARKING COMPLETED SUCCESSFULLY")

print("Results saved to:", OUTPUT_DIR)

print("=" * 100)
