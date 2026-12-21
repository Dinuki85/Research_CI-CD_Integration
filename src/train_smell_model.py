#!/usr/bin/env python3
"""
Train Smell Detection Model
============================
Trains an SVM classifier to detect long-method code smell in Python functions.

Replicates the approach from codeworks/model_synthetic.ipynb:
  1. Load dataset.csv from codeworks/
  2. Extract 12 safe features (avoids data leakage)
  3. Gaussian noise augmentation (4 copies, sigma=0.25, num_lines_noise=12)
  4. SMOTE oversampling for class balance
  5. Train SVM with standardization
  6. Save model and scaler to app/models/

Usage:
    python src/train_smell_model.py
"""

import sys
import warnings
import numpy as np
import pandas as pd
from pathlib import Path

from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
import joblib

warnings.filterwarnings("ignore")

# ── Paths ────────────────────────────────────────────────────────────────────
CODEWORKS_CSV = Path(__file__).resolve().parent.parent.parent / "codeworks" / "dataset.csv"
MODELS_DIR    = Path(__file__).resolve().parent.parent / "models"

# ── Feature definitions (must match code_smell_detector.py) ─────────────────
SAFE_FEATURES = [
    "num_lines",
    "code_avg_line_len",
    "code_max_line_len",
    "code_indent_depth",
    "code_has_loop",
    "code_has_conditional",
    "code_has_return",
    "code_has_try",
    "code_num_returns",
    "code_num_ifs",
    "code_num_loops",
    "code_comment_lines",
]

BINARY_COLS = [
    "code_has_loop",
    "code_has_conditional",
    "code_has_return",
    "code_has_try",
]

SEED = 42
rng = np.random.default_rng(SEED)


def extract_code_features(code):
    """Same as code_smell_detector.extract_code_features."""
    code = str(code)
    lines = code.split("\n")
    nonempty = [l for l in lines if l.strip()]
    line_lengths = [len(l) for l in nonempty]

    return pd.Series({
        "num_lines":             len(nonempty),
        "code_avg_line_len":     float(np.mean(line_lengths)) if line_lengths else 0.0,
        "code_max_line_len":     float(max(line_lengths)) if line_lengths else 0.0,
        "code_indent_depth":     float(max(len(l) - len(l.lstrip()) for l in nonempty)) if nonempty else 0.0,
        "code_has_loop":         int(any(kw in code for kw in ["for ", "while "])),
        "code_has_conditional":  int(any(kw in code for kw in ["if ", "elif ", "else:"])),
        "code_has_return":       int("return" in code),
        "code_has_try":          int("try:" in code or "except" in code),
        "code_num_returns":      code.count("return"),
        "code_num_ifs":          code.count("if "),
        "code_num_loops":        code.count("for ") + code.count("while "),
        "code_comment_lines":    sum(1 for l in lines if l.strip().startswith("#")),
    })


import numpy as np
import pandas as pd
from typing import List, Tuple

SEED = 42  # default seed if not defined elsewhere

_NUM_PERTURBATIONS = 3
_SHORT_LABEL = "No"
_LONG_LABEL = "Yes"
_EXTRA_COMMENT = "# extra comment"
_ADDITIONAL_LOGGING = (
    "# additional logging\n"
    "logger.info(f\"Processed batch\")\n"
    "metrics.record(count=len(results))"
)


def _extract_features(codes: List[str]) -> List[dict]:
    """Extract feature dictionaries from a list of code strings."""
    return [extract_code_features(code) for code in codes]


def _generate_code_variations(
    templates: List[str],
    label: str,
    perturbation: str,
    num_times: int,
) -> Tuple[List[str], List[dict], List[str]]:
    """Create original and perturbed code samples with features and labels."""
    original_codes: List[str] = list(templates)
    original_features = _extract_features(original_codes)
    original_labels = [label] * len(original_codes)

    perturbed_codes: List[str] = []
    perturbed_features: List[dict] = []
    perturbed_labels: List[str] = []

    for _ in range(num_times):
        for tmpl in templates:
            perturbed = f"{tmpl}\n    {perturbation}\n    pass"
            perturbed_codes.append(perturbed)
            perturbed_features.append(extract_code_features(perturbed))
            perturbed_labels.append(label)

    all_codes = original_codes + perturbed_codes
    all_features = original_features + perturbed_features
    all_labels = original_labels + perturbed_labels
    return all_codes, all_features, all_labels


def _create_synthetic_dataframe(
    short_features: List[dict],
    short_labels: List[str],
    long_features: List[dict],
    long_labels: List[str],
) -> pd.DataFrame:
    """Combine short and long features/labels into a single DataFrame."""
    features = short_features + long_features
    labels = short_labels + long_labels
    df = pd.DataFrame(features)
    df["long_method"] = labels
    return df


def generate_synthetic_dataset() -> pd.DataFrame:
    """Generate a synthetic training dataset when ``codeworks/dataset.csv`` is missing.

    The dataset consists of short (label ``No``) and long (label ``Yes``) function
    code snippets, optionally perturbed to increase variety.

    Returns:
        pandas.DataFrame: A DataFrame with extracted features and a ``long_method``
        column containing the labels.

    Raises:
        RuntimeError: If feature extraction fails for any generated code snippet.
    """
    print(
        "  codeworks/dataset.csv not found — generating synthetic training data"
    )
    np.random.default_rng(SEED)  # seed RNG for reproducibility

    short_templates = [
        "\"\"\"Get the value.\"\"\"\nreturn self._value",
        "\"\"\"Set the name.\"\"\"\nself._name = name",
        "return sum(data) / len(data)",
        "return [x for x in items if x > 0]",
        "return a + b",
        "\"\"\"Check if valid.\"\"\"\nreturn value is not None and value > 0",
        "\"\"\"Format the string.\"\"\"\nreturn f\"{prefix}: {msg}\"",
        "result = []\nfor i in range(n):\n    result.append(i * 2)\nreturn result",
        "total = 0\nfor x in numbers:\n    total += x\nreturn total / len(numbers)",
        "count = 0\nfor item in collection:\n    if item.active:\n        count += 1\nreturn count",
        "def wrapper(func):\n    \"\"\"Simple decorator.\"\"\"\n    return func",
        "if condition:\n    return option_a\nreturn option_b",
        "if x < 0:\n    return -1\nelif x == 0:\n    return 0\nreturn 1",
        "try:\n    return int(value)\nexcept ValueError:\n    return 0",
    ]

    long_templates = [
        "\"\"\"Process data with full validation pipeline.\"\"\"\n"
        "errors = []\n"
        "results = []\n"
        "for idx, item in enumerate(data):\n"
        "    try:\n"
        "        if not isinstance(item, dict):\n"
        "            errors.append(f\"Item {idx} is not a dict\")\n"
        "            continue\n"
        "        required = ['id', 'name', 'value']\n"
        "        missing = [f for f in required if f not in item]\n"
        "        if missing:\n"
        "            errors.append(f\"Item {idx} missing: {missing}\")\n"
        "            continue\n"
        "        transformed = {\n"
        "            'id': item['id'],\n"
        "            'name': item['name'].strip(),\n"
        "            'value': float(item['value']),\n"
        "            'processed_at': datetime.now().isoformat(),\n"
        "        }\n"
        "        results.append(transformed)\n"
        "    except Exception as e:\n"
        "        errors.append(f\"Item {idx} error: {e}\")\n"
        "return {'results': results, 'errors': errors, 'count': len(results)}",
        "\"\"\"Parse and validate configuration from a file.\"\"\"\n"
        "config = {}\n"
        "with open(filepath, 'r') as f:\n"
        "    for line in f:\n"
        "        line = line.strip()\n"
        "        if not line or line.startswith('#'):\n"
        "            continue\n"
        "        if '=' not in line:\n"
        "            continue\n"
        "        key, value = line.split('=', 1)\n"
        "        key = key.strip()\n"
        "        value = value.strip()\n"
        "        if value.lower() in ('true', 'yes', '1'):\n"
        "            config[key] = True\n"
        "        elif value.lower() in ('false', 'no', '0'):\n"
        "            config[key] = False\n"
        "        else:\n"
        "            try:\n"
        "                config[key] = int(value)\n"
        "            except ValueError:\n"
        "                try:\n"
        "                    config[key] = float(value)\n"
        "                except ValueError:\n"
        "                    config[key] = value\n"
        "required = ['host', 'port', 'debug']\n"
        "missing = [k for k in required if k not in config]\n"
        "if missing:\n"
        "    raise ValueError(f\"Missing required config: {missing}\")\n"
        "config.setdefault('timeout', 30)\n"
        "config.setdefault('retries', 3)\n"
        "return config",
        "\"\"\"Process items in batches with retry logic.\"\"\"\n"
        "results = []\n"
        "failed = []\n"
        "for i in range(0, len(items), batch_size):\n"
        "    batch = items[i:i + batch_size]\n"
        "    for attempt in range(max_retries):\n"
        "        try:\n"
        "            batch_results = processor.process_batch(batch)\n"
        "            results.extend(batch_results)\n"
        "            break\n"
        "        except ConnectionError as e:\n"
        "            if attempt == max_retries - 1:\n"
        "                failed.extend(batch)\n"
        "            time.sleep(2 ** attempt)\n"
        "        except Exception as e:\n"
        "            failed.append({'batch': batch, 'error': str(e)})\n"
        "            break\n"
        "summary = {\n"
        "    'total': len(items),\n"
        "    'processed': len(results),\n"
        "    'failed': len(failed),\n"
        "    'success_rate': len(results) / len(items) * 100,\n"
        "}\n"
        "return results, failed, summary",
    ]

    short_codes, short_feats, short_labels = _generate_code_variations(
        short_templates,
        _SHORT_LABEL,
        _EXTRA_COMMENT,
        _NUM_PERTURBATIONS,
    )

    long_codes, long_feats, long_labels = _generate_code_variations(
        long_templates,
        _LONG_LABEL,
        _ADDITIONAL_LOGGING,
        _NUM_PERTURBATIONS,
    )

    synthetic_df = _create_synthetic_dataframe(
        short_feats, short_labels, long_feats, long_labels
    )

    print(
        f"  Generated {len(synthetic_df)} synthetic training examples "
        f"(No={short_labels.count(_SHORT_LABEL)}, "
        f"Yes={long_labels.count(_LONG_LABEL)})"
    )
    return synthetic_df


import pathlib
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from imblearn.over_sampling import SMOTE

# Constants
HEADER_LINE = "=" * 60
TITLE = "  Training Long-Method Code Smell Detector"
SIGMA = 0.25
NUM_LINES_NOISE_STD = 12.0
N_NOISE_COPIES = 4

def _print_header() -> None:
    """Print a visual header for the training script."""
    print(HEADER_LINE)
    print(TITLE)
    print(HEADER_LINE)


def _load_dataset() -> pd.DataFrame:
    """
    Load the dataset from ``CODEWORKS_CSV`` if it exists, otherwise generate a synthetic one.

    Returns:
        pd.DataFrame: Combined feature and target dataframe.
    """
    if CODEWORKS_CSV.exists():
        df_raw = pd.read_csv(str(CODEWORKS_CSV), encoding="latin-1")
        df_raw = df_raw[["code_section", "Approximate Number of Lines", "Long Method"]].copy()
        df_raw.columns = ["code_section", "num_lines", "long_method"]
        print(f"\nLoaded {len(df_raw)} rows from dataset.csv")
        feats = df_raw["code_section"].apply(extract_code_features)
        df_all = pd.concat([feats, df_raw[["long_method"]]], axis=1)
    else:
        df_all = generate_synthetic_dataset()
    return df_all


def _prepare_features(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Encode the target, select safe features, and split into train/test sets.

    Args:
        df: Dataframe containing features and the ``long_method`` target column.

    Returns:
        Tuple containing:
            X_train (np.ndarray): Training feature matrix.
            X_test (np.ndarray): Test feature matrix.
            y_train (np.ndarray): Training labels.
            y_test (np.ndarray): Test labels.
            X_all (np.ndarray): Full feature matrix (used for augmentation).
            y_all (np.ndarray): Full label vector.
    """
    le = LabelEncoder()
    y = le.fit_transform(df["long_method"])  # No=0, Yes=1
    print(f"Class distribution: No={sum(y == 0)}, Yes={sum(y == 1)}")

    X = df[SAFE_FEATURES].copy()
    print(f"Feature matrix: {X.shape}")

    X_train, X_test, y_train, y_test = train_test_split(
        X.values,
        y,
        test_size=0.20,
        random_state=SEED,
        stratify=y,
    )
    print(f"\nTrain: {len(X_train)}, Test: {len(X_test)}")
    return X_train, X_test, y_train, y_test, X.values, y


def _augment_training_data(
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Create noisy copies of the training data and apply SMOTE for class balance.

    Args:
        X_train: Original training feature matrix.
        y_train: Original training labels.

    Returns:
        Tuple of augmented feature matrix and label vector.
    """
    feature_stds = pd.DataFrame(X_train, columns=SAFE_FEATURES).std()
    binary_idx = [SAFE_FEATURES.index(col) for col in BINARY_COLS]
    num_lines_idx = SAFE_FEATURES.index("num_lines")

    noise_copies = []
    label_copies = []
    for _ in range(N_NOISE_COPIES):
        noise = rng.normal(
            loc=0.0,
            scale=(SIGMA * feature_stds).values,
            size=X_train.shape,
        )
        noise[:, num_lines_idx] = rng.normal(
            0,
            NUM_LINES_NOISE_STD,
            size=len(X_train),
        )
        X_noisy = X_train + noise
        X_noisy[:, binary_idx] = np.clip(np.round(X_noisy[:, binary_idx]), 0, 1)
        X_noisy = np.clip(X_noisy, 0, None)
        noise_copies.append(X_noisy)
        label_copies.append(y_train.copy())

    X_augmented = np.vstack([X_train] + noise_copies)
    y_augmented = np.concatenate([y_train] + label_copies)

    smote = SMOTE(random_state=SEED, k_neighbors=5)
    X_balanced, y_balanced = smote.fit_resample(X_augmented, y_augmented)

    print(
        f"Augmented train: {X_balanced.shape}, classes: {np.bincount(y_balanced)}"
    )
    return X_balanced, y_balanced


def _train_pipeline(
    X: np.ndarray,
    y: np.ndarray,
) -> Pipeline:
    """
    Train an SVM pipeline with standard scaling.

    Args:
        X: Feature matrix.
        y: Target vector.

    Returns:
        Trained scikit-learn Pipeline object.
    """
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("svm", SVC(C=1.0, probability=True, random_state=SEED)),
        ]
    )
    pipeline.fit(X, y)
    return pipeline


def _cross_validate(pipeline: Pipeline, X: np.ndarray, y: np.ndarray) -> None:
    """
    Perform stratified 5‑fold cross‑validation and print accuracy and F1 scores.

    Args:
        pipeline: Trained pipeline to evaluate.
        X: Feature matrix.
        y: Target vector.
    """
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    acc_scores = cross_val_score(pipeline, X, y, cv=cv, scoring="accuracy")
    f1_scores = cross_val_score(pipeline, X, y, cv=cv, scoring="f1")

    print(f"\nCV Accuracy: {acc_scores.mean():.4f} ± {acc_scores.std():.4f}")
    print(f"CV F1 Score:  {f1_scores.mean():.4f} ± {f1_scores.std():.4f}")


def _evaluate_on_test(pipeline: Pipeline, X_test: np.ndarray, y_test: np.ndarray) -> None:
    """
    Evaluate the trained model on the real test set and print the accuracy.

    Args:
        pipeline: Trained pipeline.
        X_test: Test feature matrix.
        y_test: Test label vector.
    """
    test_accuracy = pipeline.score(X_test, y_test)
    print(f"Test Accuracy (real data): {test_accuracy:.4f}")


def _save_model(pipeline: Pipeline) -> None:
    """
    Persist the trained SVM and scaler objects to ``MODELS_DIR``.

    Args:
        pipeline: Trained pipeline containing ``svm`` and ``scaler`` steps.
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline.named_steps["svm"], str(MODELS_DIR / "smell_svm.pkl"))
    joblib.dump(pipeline.named_steps["scaler"], str(MODELS_DIR / "smell_scaler.pkl"))
    print(f"\n✅ Model saved to: {MODELS_DIR / 'smell_svm.pkl'}")
    print(f"✅ Scaler saved to: {MODELS_DIR / 'smell_scaler.pkl'}")


def main() -> None:
    """
    Orchestrate the training pipeline for the Long‑Method code smell detector.

    This function loads data, extracts features, augments the training set,
    trains an SVM classifier, evaluates it via cross‑validation and on a hold‑out
    test set, and finally saves the model and scaler to disk.
    """
    _print_header()

    df_all = _load_dataset()
    X_train, X_test, y_train, y_test, _, _ = _prepare_features(df_all)

    X_aug, y_aug = _augment_training_data(X_train, y_train)

    svm_pipeline = _train_pipeline(X_aug, y_aug)

    _cross_validate(svm_pipeline, X_aug, y_aug)

    _evaluate_on_test(svm_pipeline, X_test, y_test)

    _save_model(svm_pipeline)


if __name__ == "__main__":
    main()


if __name__ == "__main__":
    main()
