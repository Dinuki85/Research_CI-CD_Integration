"""
LLM Recommender
===============
Predicts the best LLM for refactoring a given Python function using trained
ML models (quality regression + metrics regression).

Reuses the feature engineering and model loading logic from
codeworks4/refactor_cli.py. The quality model predicts a continuous 0-10
refactoring quality score, and the metrics model predicts generation time
and token usage for each of the 5 supported LLMs.

Composite score (0-100): 50% quality + 20% cost + 20% time + 10% tokens.
"""

import re
import os
import sys
import csv
import warnings
import numpy as np
import joblib
from pathlib import Path

warnings.filterwarnings("ignore")

# ── Constants ────────────────────────────────────────────────────────────────
SCRIPT_DIR   = Path(__file__).resolve().parent.parent
MODELS_DIR   = SCRIPT_DIR / "models"

MODEL_ORDER = ["claude_opus", "claude_sonnet_4_6", "gemini_3_1_pro", "gemini_flash", "gpt_oss"]
MODEL_DISPLAY = {
    "claude_opus":        "Claude Opus",
    "claude_sonnet_4_6":  "Claude Sonnet 4.6",
    "gemini_3_1_pro":     "Gemini 3.1 Pro",
    "gemini_flash":       "Gemini Flash",
    "gpt_oss":            "GPT-OSS 120B",
}

# OpenRouter model slugs
OPENROUTER_MODEL_MAP = {
    "claude_opus":       "anthropic/claude-opus-4.5",
    "claude_sonnet_4_6": "anthropic/claude-sonnet-4.5",
    "gemini_3_1_pro":    "google/gemini-3.1-pro-preview",
    "gemini_flash":      "google/gemini-3.5-flash",
    "gpt_oss":           "openai/gpt-oss-120b",
}

# ── Smell names (must match refactoring_quality_ml.ipynb) ───────────────────
SMELL_NAMES = [
    "long_method", "long_param_list", "deep_nesting", "magic_numbers",
    "no_docstring", "no_type_hints", "long_lines", "commented_code", "poor_naming",
]

# ── Helper functions ─────────────────────────────────────────────────────────


def count_lines(s: str) -> int:
    if not isinstance(s, str):
        return 0
    return sum(1 for l in s.replace("\\n", "\n").split("\n") if l.strip())


def count_keywords(s: str) -> int:
    if not isinstance(s, str):
        return 0
    return sum(s.count(k) for k in ("if ", "for ", "while ", "try:", "except", "with "))


def has_docstring(s: str) -> int:
    return int(isinstance(s, str) and ('"""' in s or "'''" in s))


def has_type_hints(s: str) -> int:
    return int(isinstance(s, str) and bool(
        re.search(r"->\s*(str|int|float|bool|None|list|dict|tuple|Any|Optional|List|Dict|Tuple)", s)
    ))


def has_future_import(s: str) -> int:
    return int(isinstance(s, str) and "from __future__ import annotations" in s)


def char_token_est(s: str) -> int:
    if not isinstance(s, str):
        return 0
    return max(0, len(s.replace("\\n", "\n")) // 4)


# ── Code smell detectors ─────────────────────────────────────────────────────


import re
from typing import Dict

MAX_METHOD_LINES = 20
MAX_PARAMS = 4
INDENT_THRESHOLD = 16
ALLOWED_NUMBERS = {"0", "1", "2", "3", "10", "100", "-1", "0.0", "1.0"}
MIN_MAGIC_COUNT = 2
MAX_LINE_LENGTH = 79
MIN_COMMENTED_BLOCKS = 1
ALLOWED_VARIABLES = {
    "i",
    "j",
    "k",
    "n",
    "x",
    "y",
    "z",
    "f",
    "e",
    "v",
    "_",
    "s",
    "c",
    "p",
    "q",
}


def detect_code_smells(code_str: str) -> Dict[str, int]:
    """Detect nine common code smells in a Python source string.

    Args:
        code_str: The source code to analyze.

    Returns:
        A dictionary mapping each smell name to 0 (absent) or 1 (present).

    """
    empty_result = {smell: 0 for smell in SMELL_NAMES}
    if not isinstance(code_str, str) or len(code_str.strip()) < 5:
        return empty_result

    code = code_str.replace("\\n", "\n")
    lines = code.split("\n")
    nonempty_lines = [line for line in lines if line.strip()]

    return {
        "long_method": _has_long_method(nonempty_lines),
        "long_param_list": _has_long_param_list(code),
        "deep_nesting": _has_deep_nesting(nonempty_lines),
        "magic_numbers": _has_magic_numbers(code),
        "no_docstring": _has_no_docstring(code),
        "no_type_hints": _has_no_type_hints(code),
        "long_lines": _has_long_lines(lines),
        "commented_code": _has_commented_code(lines),
        "poor_naming": _has_poor_naming(code),
    }


def _has_long_method(nonempty_lines: list[str]) -> int:
    return int(len(nonempty_lines) > MAX_METHOD_LINES)


def _has_long_param_list(code: str) -> int:
    signature_match = re.search(r"def\s+\w+\s*\(([^)]*)\)", code)
    if not signature_match:
        return 0
    params = [
        param.strip()
        for param in signature_match.group(1).split(",")
        if param.strip() and param.strip() not in ("self", "cls")
    ]
    return int(len(params) > MAX_PARAMS)


def _has_deep_nesting(nonempty_lines: list[str]) -> int:
    if not nonempty_lines:
        return 0
    max_indent = max(len(line) - len(line.lstrip()) for line in nonempty_lines)
    return int(max_indent >= INDENT_THRESHOLD)


def _has_magic_numbers(code: str) -> int:
    numbers = re.findall(r"(?<!\w)(\d+\.?\d*)(?!\w)", code)
    magic = [num for num in numbers if num not in ALLOWED_NUMBERS]
    return int(len(magic) > MIN_MAGIC_COUNT)


def _has_no_docstring(code: str) -> int:
    return int('"""' not in code and "'''" not in code)


def _has_no_type_hints(code: str) -> int:
    type_hint_pattern = r"->\s*\w|:\s*(str|int|float|bool|None|list|dict|tuple|Any|Optional|List|Dict|Tuple)"
    return int(not bool(re.search(type_hint_pattern, code)))


def _has_long_lines(lines: list[str]) -> int:
    return int(any(len(line) > MAX_LINE_LENGTH for line in lines))


def _has_commented_code(lines: list[str]) -> int:
    commented = [
        line
        for line in lines
        if re.match(
            r"\s*#\s*(if |for |while |return |self\.|import |def |class |print\()", line
        )
    ]
    return int(len(commented) >= MIN_COMMENTED_BLOCKS)


def _has_poor_naming(code: str) -> int:
    poor_vars = [
        var
        for var in re.findall(r"\b([a-zA-Z])\s*(?:\+|-|\*|\/)?=(?!=)", code)
        if var.lower() not in ALLOWED_VARIABLES
    ]
    return int(len(poor_vars) > 1)


def count_smells(code_str: str) -> int:
    return sum(detect_code_smells(code_str).values())


# ── Model loading ────────────────────────────────────────────────────────────

_models_loaded = False
_q_regressors = {}
_q_scaler = None
_q_le = None
_q_stats = None
_q_meta = None
_m_time = {}
_m_tokens = {}
_m_scaler = None
_m_le = None
_m_stats = None
_m_meta = None
_prices = {}


def _safe_joblib_load(path):
    """Try to load a joblib pickle. Return None on failure (version mismatch)."""
    try:
        return joblib.load(str(path))
    except Exception as e:
        print(f"  [llm_recommender] ⚠ Could not load {path.name}: {e}", file=sys.stderr)
        print(f"  [llm_recommender]   Using fallback defaults.", file=sys.stderr)
        return None


import csv
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

# Constants for model names and prefixes
QUALITY_MODEL_NAMES: List[str] = [
    "ridge_regression",
    "decision_tree",
    "random_forest",
    "gradient_boosting",
    "xgboost",
    "svr",
]

METRICS_MODEL_NAMES: List[str] = [
    "ridge",
    "random_forest",
    "gradient_boosting",
    "xgboost",
]

METRICS_PREFIXES: List[tuple[Dict[str, Any], str]] = []  # Filled at runtime


def _load_quality_models() -> None:
    """Load quality regressors and related artifacts."""
    global _q_regressors, _q_scaler, _q_le, _q_stats, _q_meta

    for name in QUALITY_MODEL_NAMES:
        model_path: Path = MODELS_DIR / f"quality_{name}.pkl"
        if model_path.exists():
            loaded = _safe_joblib_load(model_path)
            if loaded is not None:
                _q_regressors[name] = loaded

    _q_scaler = _safe_joblib_load(MODELS_DIR / "quality_scaler.pkl")
    _q_le = _safe_joblib_load(MODELS_DIR / "quality_label_encoder.pkl")
    _q_stats = _safe_joblib_load(MODELS_DIR / "quality_stats.pkl")
    _q_meta = _safe_joblib_load(MODELS_DIR / "quality_meta.pkl")


def _load_metrics_models() -> None:
    """Load metrics regressors and related artifacts."""
    global _m_time, _m_tokens, _m_scaler, _m_le, _m_stats, _m_meta

    prefixes: List[tuple[Dict[str, Any], str]] = [
        (_m_time, "metrics_time"),
        (_m_tokens, "metrics_tokens"),
    ]

    for name in METRICS_MODEL_NAMES:
        for container, prefix in prefixes:
            model_path: Path = MODELS_DIR / f"{prefix}_{name}.pkl"
            if model_path.exists():
                loaded = _safe_joblib_load(model_path)
                if loaded is not None:
                    container[name] = loaded

    _m_scaler = _safe_joblib_load(MODELS_DIR / "metrics_scaler.pkl")
    _m_le = _safe_joblib_load(MODELS_DIR / "metrics_label_encoder.pkl")
    _m_stats = _safe_joblib_load(MODELS_DIR / "metrics_stats.pkl")
    _m_meta = _safe_joblib_load(MODELS_DIR / "metrics_meta.pkl")


def _load_prices() -> None:
    """Load pricing information from CSV into the _prices dictionary."""
    global _prices

    prices_path: Path = SCRIPT_DIR / "price.csv"
    if not prices_path.exists():
        return

    with open(str(prices_path), newline="") as file_handle:
        reader = csv.DictReader(file_handle)
        for row in reader:
            key: Optional[str] = (
                row.get("Model Family")
                or row.get("Model")
                or row.get("model")
            )
            input_val: Optional[str] = row.get("Input") or row.get("input")
            if not key or not input_val:
                continue

            numbers = re.findall(r"[0-9]+\.?[0-9]*(?:e[+-]?\d+)?", input_val.strip())
            try:
                values = [float(num) for num in numbers]
                if values:
                    _prices[key.strip()] = sum(values) / len(values)
            except Exception:
                continue


def _load_models() -> None:
    """Load all model artifacts and pricing data if not already loaded.

    This function populates global dictionaries and variables with
    regressors, scalers, label encoders, statistics, metadata, and price
    information. It is safe to call multiple times; subsequent calls are
    no‑ops after the first successful load.

    Raises:
        Any exception raised by the underlying loading utilities is
        propagated to the caller.
    """
    global _models_loaded

    if _models_loaded:
        return

    _load_quality_models()
    _load_metrics_models()
    _load_prices()

    _models_loaded = True


# ── Feature engineering ──────────────────────────────────────────────────────


import numpy as np

# Constants
LONG_METHOD_THRESHOLD = 15
SMALL_EPSILON = 1.0  # used to avoid division by zero


def _compute_structural_features(
    original: str,
    refactored: str,
    function_name: str,
    model_encoding: int,
    repo_stats: dict,
) -> list[float]:
    """Calculate structural features for a function.

    Args:
        original: Original source code of the function.
        refactored: Refactored source code of the function.
        function_name: Name of the function.
        model_encoding: Integer encoding used by the model.
        repo_stats: Dictionary with repository statistics.

    Returns:
        List of 19 float structural feature values.
    """
    orig_lines = float(count_lines(original))
    refact_lines = float(count_lines(refactored))

    long_method = int(orig_lines > LONG_METHOD_THRESHOLD)
    line_delta = orig_lines - refact_lines
    line_delta_ratio = line_delta / (orig_lines + SMALL_EPSILON)

    has_future = int(has_future_import(refactored))
    has_doc = int(has_docstring(refactored))
    has_type = int(has_type_hints(refactored))

    proxy_complexity = float(count_keywords(refactored))
    orig_complexity = float(count_keywords(original))
    complexity_delta = orig_complexity - proxy_complexity

    name_len = float(len(str(function_name)))
    is_private = int(str(function_name).startswith("_")
                     and not str(function_name).startswith("__"))
    is_dunder = int(str(function_name).startswith("__")
                    and str(function_name).endswith("__"))
    is_test = int(str(function_name).startswith("test"))

    repo_avg = float(repo_stats.get("global_repo_mean", orig_lines))
    file_avg = float(repo_stats.get("global_file_mean", orig_lines))
    global_max = float(repo_stats.get("global_max_lines", max(orig_lines, 1)))
    norm_line_count = orig_lines / (global_max + SMALL_EPSILON)

    return [
        orig_lines,
        long_method,
        refact_lines,
        line_delta,
        line_delta_ratio,
        has_future,
        has_doc,
        has_type,
        proxy_complexity,
        orig_complexity,
        complexity_delta,
        name_len,
        is_private,
        is_dunder,
        is_test,
        repo_avg,
        file_avg,
        norm_line_count,
        float(model_encoding),
    ]


def _compute_smell_features(
    original: str,
    refactored: str,
) -> list[float]:
    """Calculate smell‑related features for a function.

    Args:
        original: Original source code of the function.
        refactored: Refactored source code of the function.

    Returns:
        List of 31 float smell feature values.
    """
    orig_smells = detect_code_smells(original)
    refact_smells = detect_code_smells(refactored)

    orig_total = float(sum(orig_smells.values()))
    refact_total = float(sum(refact_smells.values()))
    reduction = max(0, orig_total - refact_total)
    reduction_ratio = reduction / (orig_total + SMALL_EPSILON)

    agg_features = [
        orig_total,
        refact_total,
        reduction,
        reduction_ratio,
    ]

    orig_per = [float(orig_smells[name]) for name in SMELL_NAMES]
    refact_per = [float(refact_smells[name]) for name in SMELL_NAMES]
    fixed_per = [
        float(max(0, orig_smells[name] - refact_smells[name]))
        for name in SMELL_NAMES
    ]

    return agg_features + orig_per + refact_per + fixed_per


def quality_features(
    orig_code: str,
    refact_code: str,
    func_name: str,
    model_enc: int,
) -> np.ndarray:
    """Build a 50‑dimensional feature vector for quality prediction.

    Args:
        orig_code: Original function source code.
        refact_code: Refactored function source code.
        func_name: Name of the function.
        model_enc: Integer encoding for the model.

    Returns:
        NumPy array of shape (1, 50) containing float features.

    Raises:
        KeyError: If required repository statistics are missing.
    """
    repo_stats = _q_stats  # Global repository statistics

    structural = _compute_structural_features(
        original=orig_code,
        refactored=refact_code,
        function_name=func_name,
        model_encoding=model_enc,
        repo_stats=repo_stats,
    )

    smells = _compute_smell_features(
        original=orig_code,
        refactored=refact_code,
    )

    feature_vector = structural + smells
    return np.array([feature_vector], dtype=float)


def metrics_features(orig_code: str, refact_code: str, func_name: str,
                     model_enc: int) -> np.ndarray:
    """Build 23 features for metrics (time/tokens) prediction."""
    m_stats = _m_stats

    orig_lines = float(count_lines(orig_code))
    long_method = int(orig_lines > 15)
    orig_complexity = count_keywords(orig_code)
    orig_char_tokens = char_token_est(orig_code)
    refact_lines = float(count_lines(refact_code))
    refact_complexity = count_keywords(refact_code)
    refact_char_tokens = char_token_est(refact_code)
    hds = has_docstring(refact_code)
    hth = has_type_hints(refact_code)
    hfi = has_future_import(refact_code)
    line_delta = orig_lines - refact_lines
    line_delta_ratio = line_delta / (orig_lines + 1)
    complexity_delta = orig_complexity - refact_complexity
    token_delta = orig_char_tokens - refact_char_tokens
    est_input_tokens = orig_char_tokens + 250
    est_output_tokens = refact_char_tokens
    func_name_len = len(str(func_name))
    is_private = int(str(func_name).startswith("_") and not str(func_name).startswith("__"))
    is_dunder = int(str(func_name).startswith("__") and str(func_name).endswith("__"))
    is_test_func = int(str(func_name).startswith("test"))
    repo_avg_orig_lines = float(m_stats.get("global_repo_mean", orig_lines))
    file_avg_orig_lines = float(m_stats.get("global_file_mean", orig_lines))

    return np.array([[
        orig_lines, long_method, orig_complexity, orig_char_tokens,
        refact_lines, refact_complexity, refact_char_tokens,
        hds, hth, hfi,
        line_delta, line_delta_ratio, complexity_delta, token_delta,
        est_input_tokens, est_output_tokens,
        func_name_len, is_private, is_dunder, is_test_func,
        repo_avg_orig_lines, file_avg_orig_lines,
        model_enc,
    ]], dtype=float)


# ── Prediction ───────────────────────────────────────────────────────────────


import numpy as np
from typing import Any, Dict, List, Optional, Tuple

# Default values used when models or data are unavailable
DEFAULT_QUALITY_SCORE = 5.0
DEFAULT_PRED_TIME_MS = 2000
DEFAULT_PRED_TOKENS = 500


def _encode_model(
    model_name: str,
    label_encoder: Optional[Any],
    fallback_order: List[str],
) -> int:
    """Encode a model name using a label encoder or its index in fallback_order."""
    try:
        if label_encoder is not None:
            return int(label_encoder.transform([model_name])[0])
    except Exception:
        pass
    return fallback_order.index(model_name)


def _predict_quality(
    orig_code: str,
    refact_proxy: str,
    func_name: str,
    model_enc: int,
    models_available: bool,
    best_q_safe: str,
    best_q_name: str,
    q_regressors: Dict[str, Any],
    q_scaler: Optional[Any],
    q_scaled_models: List[str],
) -> float:
    """Return a quality score between 0 and 10."""
    if not (models_available and best_q_safe in q_regressors):
        return DEFAULT_QUALITY_SCORE

    features = quality_features(orig_code, refact_proxy, func_name, model_enc)
    reg = q_regressors[best_q_safe]

    try:
        if q_scaler is not None and best_q_name in q_scaled_models:
            features_input = q_scaler.transform(features)
        else:
            features_input = features
        raw = reg.predict(features_input)[0]
        return float(np.clip(raw, 0.0, 10.0))
    except Exception:
        return DEFAULT_QUALITY_SCORE


def _predict_metrics(
    orig_code: str,
    refact_proxy: str,
    func_name: str,
    model_enc: int,
    metrics_available: bool,
    best_time_name: str,
    best_tokens_name: str,
    time_regressors: Dict[str, Any],
    token_regressors: Dict[str, Any],
) -> Tuple[int, int]:
    """Return predicted time (ms) and token count."""
    if not metrics_available:
        return DEFAULT_PRED_TIME_MS, DEFAULT_PRED_TOKENS

    features = metrics_features(orig_code, refact_proxy, func_name, model_enc)
    time_reg = time_regressors.get(best_time_name)
    token_reg = token_regressors.get(best_tokens_name)

    if time_reg is None or token_reg is None:
        return DEFAULT_PRED_TIME_MS, DEFAULT_PRED_TOKENS

    try:
        pred_time = int(np.expm1(time_reg.predict(features)[0]))
        pred_tokens = int(np.expm1(token_reg.predict(features)[0]))
        return pred_time, pred_tokens
    except Exception:
        return DEFAULT_PRED_TIME_MS, DEFAULT_PRED_TOKENS


def _get_price_per_token(
    model_name: str,
    prices: Dict[str, Any],
) -> float:
    """Resolve the price per token for a given model."""
    try:
        price = float(prices.get(model_name, 0.0))
        if price != 0.0:
            return price
        for key, value in prices.items():
            normalized_key = key.lower().replace(" ", "_")
            if (
                normalized_key == model_name
                or model_name in normalized_key
                or normalized_key in model_name
            ):
                return float(value)
    except Exception:
        pass
    return 0.0


def _normalize_array(arr: np.ndarray) -> np.ndarray:
    """Scale array to [0, 1]; return 0.5 when all values are equal."""
    rng = arr.max() - arr.min()
    if rng > 0:
        return (arr - arr.min()) / rng
    return np.full_like(arr, 0.5, dtype=float)


def _compute_composite_score(results: Dict[str, Dict[str, Any]]) -> None:
    """Add a composite score (0‑100) to each LLM entry in results."""
    llm_names = list(results.keys())
    scores = np.array(
        [results[l]["quality_score"] for l in llm_names], dtype=float
    )
    times = np.array(
        [results[l]["pred_time_ms"] for l in llm_names], dtype=float
    )
    tokens = np.array(
        [results[l]["pred_tokens"] for l in llm_names], dtype=float
    )
    costs = np.array(
        [results[l].get("pred_cost", 0.0) for l in llm_names], dtype=float
    )

    norm_scores = _normalize_array(scores)
    norm_costs = _normalize_array(costs)
    norm_times = _normalize_array(times)
    norm_tokens = _normalize_array(tokens)

    composite = (
        0.50 * norm_scores
        + 0.20 * (1.0 - norm_costs)
        + 0.20 * (1.0 - norm_times)
        + 0.10 * (1.0 - norm_tokens)
    ) * 100.0

    for idx, name in enumerate(llm_names):
        results[name]["composite"] = float(composite[idx])


def predict_all_llms(
    orig_code: str,
    func_name: str = "unknown_function",
) -> Dict[str, Dict[str, Any]]:
    """Predict quality, time, token usage and cost for each LLM.

    Args:
        orig_code: Original source code string.
        func_name: Name of the function being evaluated.

    Returns:
        A dictionary keyed by LLM name. Each value contains:
            quality_score, pred_time_ms, pred_tokens, pred_cost,
            price_per_token, openrouter_slug, display_name, composite.

    Raises:
        Any exception raised by underlying model loading is caught and
        defaults are used instead.
    """
    _load_models()
    refact_proxy = orig_code

    models_available = bool(_q_regressors) and _q_scaler is not None and _q_le is not None
    metrics_available = bool(_m_time) and _m_scaler is not None and _m_le is not None

    if models_available and _q_meta is not None:
        best_q_name = _q_meta["best_model"]
        best_q_safe = best_q_name.lower().replace(" ", "_")
        q_scaled_models = (
            _q_stats.get("scaled_models", ["Ridge Regression", "SVR"])
            if _q_stats is not None
            else []
        )
    else:
        best_q_name = ""
        best_q_safe = ""
        q_scaled_models = []

    if metrics_available and _m_meta is not None:
        best_time_name = (
            _m_meta.get("best_time_model", "gradient_boosting")
            .lower()
            .replace(" ", "_")
        )
        best_tokens_name = (
            _m_meta.get("best_tokens_model", "gradient_boosting")
            .lower()
            .replace(" ", "_")
        )
    else:
        best_time_name = ""
        best_tokens_name = ""

    results: Dict[str, Dict[str, Any]] = {}
    for llm in MODEL_ORDER:
        q_enc = _encode_model(llm, _q_le, MODEL_ORDER)
        m_enc = _encode_model(llm, _m_le, MODEL_ORDER)

        quality_score = _predict_quality(
            orig_code,
            refact_proxy,
            func_name,
            q_enc,
            models_available,
            best_q_safe,
            best_q_name,
            _q_regressors,
            _q_scaler,
            q_scaled_models,
        )

        pred_time_ms, pred_tokens = _predict_metrics(
            orig_code,
            refact_proxy,
            func_name,
            m_enc,
            metrics_available,
            best_time_name,
            best_tokens_name,
            _m_time,
            _m_tokens,
        )

        price_per_token = _get_price_per_token(llm, _prices)

        results[llm] = {
            "quality_score": quality_score,
            "pred_time_ms": pred_time_ms,
            "pred_tokens": pred_tokens,
            "pred_cost": float(pred_tokens) * price_per_token,
            "price_per_token": price_per_token,
            "openrouter_slug": OPENROUTER_MODEL_MAP.get(llm, llm),
            "display_name": MODEL_DISPLAY.get(llm, llm),
        }

    _compute_composite_score(results)
    return results


def get_best_llm(orig_code: str, func_name: str = "unknown_function") -> dict:
    """
    Returns the single best LLM recommendation with full details.

    Returns:
        {
            "model_key": "claude_opus",
            "display_name": "Claude Opus",
            "openrouter_slug": "anthropic/claude-3-opus",
            "quality_score": 8.5,
            "pred_time_ms": 15000,
            "pred_tokens": 1200,
            "pred_cost": 0.0005,
            "composite": 92.3,
            "all_models": { ... }   # full ranking for reference
        }
    """
    results = predict_all_llms(orig_code, func_name)
    best_key = max(results, key=lambda k: results[k]["composite"])
    return {
        "model_key": best_key,
        **results[best_key],
        "all_models": results,
    }


def get_ranking(orig_code: str, func_name: str = "unknown_function") -> list:
    """
    Return a ranked list of all LLMs by composite score (descending).
    Each entry contains all prediction details.
    """
    results = predict_all_llms(orig_code, func_name)
    ranked = sorted(results.items(), key=lambda x: x[1]["composite"], reverse=True)
    return [{"model_key": k, **v} for k, v in ranked]
