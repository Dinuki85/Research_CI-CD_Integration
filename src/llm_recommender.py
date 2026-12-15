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
from typing import Dict, List

# Threshold constants
LONG_METHOD_THRESHOLD = 20
LONG_PARAM_THRESHOLD = 4
DEEP_NESTING_INDENT = 16
MAGIC_NUMBERS_LIMIT = 2
LONG_LINE_LENGTH = 79
COMMENTED_CODE_MIN = 1
POOR_NAMING_LIMIT = 1

# Allowed literals for magic number detection
_ALLOWED_NUMBERS = {
    "0", "1", "2", "3", "10", "100", "-1", "0.0", "1.0"
}

# Allowed single‑character variable names
_ALLOWED_VARIABLES = {
    "i", "j", "k", "n", "x", "y", "z", "f", "e", "v",
    "_", "s", "c", "p", "q"
}


def _extract_nonempty_lines(code: str) -> List[str]:
    """Return a list of non‑empty lines from the source code."""
    return [line for line in code.split("\n") if line.strip()]


def _has_long_method(nonempty_lines: List[str]) -> int:
    """Detect if the method exceeds the line count threshold."""
    return int(len(nonempty_lines) > LONG_METHOD_THRESHOLD)


def _has_long_param_list(code: str) -> int:
    """Detect if a function definition has too many parameters."""
    match = re.search(r"def\s+\w+\s*\(([^)]*)\)", code)
    if not match:
        return 0
    params = [
        p.strip()
        for p in match.group(1).split(",")
        if p.strip() and p.strip() not in ("self", "cls")
    ]
    return int(len(params) > LONG_PARAM_THRESHOLD)


def _has_deep_nesting(nonempty_lines: List[str]) -> int:
    """Detect deep nesting based on indentation depth."""
    if not nonempty_lines:
        return 0
    max_indent = max(len(line) - len(line.lstrip()) for line in nonempty_lines)
    return int(max_indent >= DEEP_NESTING_INDENT)


def _has_magic_numbers(code: str) -> int:
    """Detect excessive use of magic numbers."""
    numbers = re.findall(r"(?<!\w)(\d+\.?\d*)(?!\w)", code)
    magic = [n for n in numbers if n not in _ALLOWED_NUMBERS]
    return int(len(magic) > MAGIC_NUMBERS_LIMIT)


def _has_no_docstring(code: str) -> int:
    """Detect missing module‑level docstring."""
    return int('"""' not in code and "'''" not in code)


def _has_no_type_hints(code: str) -> int:
    """Detect absence of type hints in function signatures."""
    pattern = r"->\s*\w|:\s*(str|int|float|bool|None|list|dict|tuple|Any|Optional|List|Dict|Tuple)"
    return int(not bool(re.search(pattern, code)))


def _has_long_lines(lines: List[str]) -> int:
    """Detect any line exceeding the maximum allowed length."""
    return int(any(len(line) > LONG_LINE_LENGTH for line in lines))


def _has_commented_code(lines: List[str]) -> int:
    """Detect commented‑out code fragments."""
    commented = [
        line
        for line in lines
        if re.match(
            r"\s*#\s*(if |for |while |return |self\.|import |def |class |print\()", line
        )
    ]
    return int(len(commented) >= COMMENTED_CODE_MIN)


def _has_poor_naming(code: str) -> int:
    """Detect poor variable naming (single‑letter names not in the allowed set)."""
    candidates = re.findall(r"\b([a-zA-Z])\s*(?:\+|-|\*|/)?=(?!=)", code)
    poor = [v for v in candidates if v.lower() not in _ALLOWED_VARIABLES]
    return int(len(poor) > POOR_NAMING_LIMIT)


def detect_code_smells(code_str: str) -> Dict[str, int]:
    """Detect a set of common code smells in a Python source string.

    Args:
        code_str: The source code to analyze.

    Returns:
        A dictionary mapping each smell name to 0 (absent) or 1 (present).

    Raises:
        TypeError: If ``code_str`` is not a string.
    """
    if not isinstance(code_str, str):
        raise TypeError("code_str must be a string")

    if len(code_str.strip()) < 5:
        return {smell: 0 for smell in SMELL_NAMES}

    normalized_code = code_str.replace("\\n", "\n")
    all_lines = normalized_code.split("\n")
    nonempty_lines = _extract_nonempty_lines(normalized_code)

    smells: Dict[str, int] = {
        "long_method": _has_long_method(nonempty_lines),
        "long_param_list": _has_long_param_list(normalized_code),
        "deep_nesting": _has_deep_nesting(nonempty_lines),
        "magic_numbers": _has_magic_numbers(normalized_code),
        "no_docstring": _has_no_docstring(normalized_code),
        "no_type_hints": _has_no_type_hints(normalized_code),
        "long_lines": _has_long_lines(all_lines),
        "commented_code": _has_commented_code(all_lines),
        "poor_naming": _has_poor_naming(normalized_code),
    }

    return smells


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

# Constants for model directories and filenames
QUALITY_REGRESSOR_NAMES: List[str] = [
    "ridge_regression",
    "decision_tree",
    "random_forest",
    "gradient_boosting",
    "xgboost",
    "svr",
]

METRICS_REGRESSOR_NAMES: List[str] = [
    "ridge",
    "random_forest",
    "gradient_boosting",
    "xgboost",
]

METRICS_PREFIXES: List[tuple[Dict[str, Any], str]] = []  # Filled at runtime


def _load_models() -> None:
    """Load all machine‑learning artefacts required by the package.

    This function populates several global containers with regressors,
    scalers, label encoders, statistics, metadata and price information.
    It is safe to call multiple times; subsequent calls become no‑ops.

    Raises:
        Any exception raised by the underlying ``_safe_joblib_load`` call
        propagates to the caller.
    """
    global _models_loaded, _q_regressors, _q_scaler, _q_le, _q_stats, _q_meta
    global _m_time, _m_tokens, _m_scaler, _m_le, _m_stats, _m_meta, _prices

    if _models_loaded:
        return

    _load_quality_models()
    _load_metrics_models()
    _load_price_data()

    _models_loaded = True


def _load_quality_models() -> None:
    """Load quality‑related regressors and supporting artefacts."""
    global _q_regressors, _q_scaler, _q_le, _q_stats, _q_meta

    for name in QUALITY_REGRESSOR_NAMES:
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
    """Load metrics‑related regressors and supporting artefacts."""
    global _m_time, _m_tokens, _m_scaler, _m_le, _m_stats, _m_meta

    # Prepare prefix‑to‑dictionary mapping for time and token metrics
    prefixes: List[tuple[Dict[str, Any], str]] = [
        (_m_time, "metrics_time"),
        (_m_tokens, "metrics_tokens"),
    ]

    for name in METRICS_REGRESSOR_NAMES:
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


def _load_price_data() -> None:
    """Parse ``price.csv`` and populate the ``_prices`` mapping."""
    global _prices

    prices_path: Path = SCRIPT_DIR / "price.csv"
    if not prices_path.exists():
        return

    with open(str(prices_path), newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            key: Optional[str] = (
                row.get("Model Family")
                or row.get("Model")
                or row.get("model")
            )
            inp: Optional[str] = row.get("Input") or row.get("input")
            if not key or not inp:
                continue

            numbers: List[str] = re.findall(r"[0-9]+\.?[0-9]*(?:e[+-]?\d+)?", inp.strip())
            try:
                values: List[float] = [float(num) for num in numbers]
                if values:
                    _prices[key.strip()] = sum(values) / len(values)
            except Exception:
                continue


# ── Feature engineering ──────────────────────────────────────────────────────


import numpy as np
from typing import Dict, List, Any

# Magic numbers
LONG_METHOD_THRESHOLD = 15
EPSILON = 1.0

def _compute_structural_features(
    original_code: str,
    refactored_code: str,
    function_name: str,
    model_encoding: int,
    q_stats: Dict[str, Any],
) -> List[float]:
    """Calculate structural features for a function.

    Args:
        original_code: Source code of the original function.
        refactored_code: Source code after refactoring.
        function_name: Name of the function.
        model_encoding: Integer encoding for the model.
        q_stats: Dictionary with repository statistics.

    Returns:
        List of structural feature values.
    """
    original_line_count = float(count_lines(original_code))
    long_method_flag = int(original_line_count > LONG_METHOD_THRESHOLD)

    refactored_line_count = float(count_lines(refactored_code))
    line_delta = original_line_count - refactored_line_count
    line_delta_ratio = line_delta / (original_line_count + EPSILON)

    has_future_imp = has_future_import(refactored_code)
    has_doc = has_docstring(refactored_code)
    has_type = has_type_hints(refactored_code)

    refact_complexity = count_keywords(refactored_code)
    original_complexity = count_keywords(original_code)
    complexity_delta = original_complexity - refact_complexity

    func_name_len = len(str(function_name))
    is_private = int(str(function_name).startswith("_") and not str(function_name).startswith("__"))
    is_dunder = int(str(function_name).startswith("__") and str(function_name).endswith("__"))
    is_test = int(str(function_name).startswith("test"))

    repo_avg = float(q_stats.get("global_repo_mean", original_line_count))
    file_avg = float(q_stats.get("global_file_mean", original_line_count))
    global_max = float(q_stats.get("global_max_lines", max(original_line_count, EPSILON)))
    normalized_line_count = original_line_count / (global_max + EPSILON)

    return [
        original_line_count,
        long_method_flag,
        refactored_line_count,
        line_delta,
        line_delta_ratio,
        has_future_imp,
        has_doc,
        has_type,
        refact_complexity,
        original_complexity,
        complexity_delta,
        func_name_len,
        is_private,
        is_dunder,
        is_test,
        repo_avg,
        file_avg,
        normalized_line_count,
        model_encoding,
    ]


def _compute_smell_features(
    original_code: str,
    refactored_code: str,
) -> List[float]:
    """Calculate code‑smell related features.

    Args:
        original_code: Source code of the original function.
        refactored_code: Source code after refactoring.

    Returns:
        List of smell feature values.
    """
    original_smells = detect_code_smells(original_code)
    refactored_smells = detect_code_smells(refactored_code)

    original_smell_count = sum(original_smells.values())
    refactored_smell_count = sum(refactored_smells.values())
    smell_reduction = max(0, original_smell_count - refactored_smell_count)
    smell_reduction_ratio = smell_reduction / (original_smell_count + EPSILON)

    agg_features = [
        original_smell_count,
        refactored_smell_count,
        smell_reduction,
        smell_reduction_ratio,
    ]

    original_per = [original_smells[name] for name in SMELL_NAMES]
    refactored_per = [refactored_smells[name] for name in SMELL_NAMES]
    fixed_per = [
        max(0, original_smells[name] - refactored_smells[name]) for name in SMELL_NAMES
    ]

    return agg_features + original_per + refactored_per + fixed_per


def quality_features(
    original_code: str,
    refactored_code: str,
    function_name: str,
    model_encoding: int,
) -> np.ndarray:
    """Build a 50‑dimensional feature vector for quality prediction.

    Args:
        original_code: Source code before refactoring.
        refactored_code: Source code after refactoring.
        function_name: Name of the function being analyzed.
        model_encoding: Integer encoding representing the model configuration.

    Returns:
        A NumPy array of shape (1, 50) containing the feature vector as floats.
    """
    structural = _compute_structural_features(
        original_code,
        refactored_code,
        function_name,
        model_encoding,
        _q_stats,
    )
    smell = _compute_smell_features(original_code, refactored_code)
    return np.array([structural + smell], dtype=float)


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


from typing import Any, Dict, List, Optional
import numpy as np

DEFAULT_QUALITY_SCORE = 5.0
DEFAULT_PRED_TIME_MS = 2000
DEFAULT_PRED_TOKENS = 500


def _encode_label(
    label: str,
    encoder: Optional[Any],
    fallback_order: List[str],
) -> int:
    """Encode a model name using a label encoder or fallback order."""
    try:
        return int(encoder.transform([label])[0]) if encoder is not None else fallback_order.index(label)
    except Exception:
        return fallback_order.index(label)


def _predict_quality(
    orig_code: str,
    refact_proxy: str,
    func_name: str,
    enc: int,
) -> float:
    """Predict quality score (0‑10) for a single LLM."""
    if not (_q_regressors and _q_scaler is not None and _q_le is not None and _q_meta):
        return DEFAULT_QUALITY_SCORE

    best_q_name = _q_meta.get("best_model", "")
    best_q_safe = best_q_name.lower().replace(" ", "_")
    q_scaled_models = _q_stats.get("scaled_models", []) if _q_stats else []

    if best_q_safe not in _q_regressors:
        return DEFAULT_QUALITY_SCORE

    q_features = quality_features(orig_code, refact_proxy, func_name, enc)
    reg = _q_regressors[best_q_safe]

    try:
        if _q_scaler is not None and best_q_name in q_scaled_models:
            q_input = _q_scaler.transform(q_features)
        else:
            q_input = q_features
        raw = reg.predict(q_input)[0]
        return float(np.clip(raw, 0.0, 10.0))
    except Exception:
        return DEFAULT_QUALITY_SCORE


def _predict_metrics(
    orig_code: str,
    refact_proxy: str,
    func_name: str,
    enc: int,
) -> tuple[int, int]:
    """Predict generation time (ms) and token count for a single LLM."""
    if not (_m_time and _m_scaler is not None and _m_le is not None and _m_meta):
        return DEFAULT_PRED_TIME_MS, DEFAULT_PRED_TOKENS

    best_time_name = _m_meta.get("best_time_model", "gradient_boosting").lower().replace(" ", "_")
    best_tokens_name = _m_meta.get("best_tokens_model", "gradient_boosting").lower().replace(" ", "_")

    time_reg = _m_time.get(best_time_name)
    tokens_reg = _m_tokens.get(best_tokens_name)

    if time_reg is None or tokens_reg is None:
        return DEFAULT_PRED_TIME_MS, DEFAULT_PRED_TOKENS

    m_features = metrics_features(orig_code, refact_proxy, func_name, enc)

    try:
        time_ms = int(np.expm1(time_reg.predict(m_features)[0]))
        tokens = int(np.expm1(tokens_reg.predict(m_features)[0]))
        return time_ms, tokens
    except Exception:
        return DEFAULT_PRED_TIME_MS, DEFAULT_PRED_TOKENS


def _lookup_price(llm: str) -> float:
    """Return price per token for the given LLM, falling back to similar names."""
    try:
        price = float(_prices.get(llm, 0.0))
        if price != 0.0:
            return price
        for name, value in _prices.items():
            normalized = name.lower().replace(" ", "_")
            if normalized == llm or llm in normalized or normalized in llm:
                return float(value)
    except Exception:
        pass
    return 0.0


def _normalize_array(arr: np.ndarray) -> np.ndarray:
    """Scale array to [0, 1]; return 0.5 for constant arrays."""
    rng = arr.max() - arr.min()
    if rng > 0:
        return (arr - arr.min()) / rng
    return np.full_like(arr, 0.5, dtype=float)


def predict_all_llms(orig_code: str, func_name: str = "unknown_function") -> Dict[str, Dict[str, Any]]:
    """Predict quality, time, token usage and cost for each LLM.

    Args:
        orig_code: Original source code to evaluate.
        func_name: Name of the function being evaluated.

    Returns:
        Mapping from LLM name to a dictionary of prediction metrics, including a
        composite score (0‑100).

    Raises:
        None.
    """
    _load_models()
    refact_proxy = orig_code

    results: Dict[str, Dict[str, Any]] = {}
    for llm in MODEL_ORDER:
        q_enc = _encode_label(llm, _q_le, MODEL_ORDER)
        m_enc = _encode_label(llm, _m_le, MODEL_ORDER)

        quality_score = _predict_quality(orig_code, refact_proxy, func_name, q_enc)
        pred_time_ms, pred_tokens = _predict_metrics(orig_code, refact_proxy, func_name, m_enc)

        price_per_token = _lookup_price(llm)
        pred_cost = float(pred_tokens) * price_per_token

        results[llm] = {
            "quality_score": quality_score,
            "pred_time_ms": pred_time_ms,
            "pred_tokens": pred_tokens,
            "pred_cost": pred_cost,
            "price_per_token": price_per_token,
            "openrouter_slug": OPENROUTER_MODEL_MAP.get(llm, llm),
            "display_name": MODEL_DISPLAY.get(llm, llm),
        }

    llm_names = list(results.keys())
    scores = np.array([results[n]["quality_score"] for n in llm_names], dtype=float)
    times = np.array([results[n]["pred_time_ms"] for n in llm_names], dtype=float)
    tokens = np.array([results[n]["pred_tokens"] for n in llm_names], dtype=float)
    costs = np.array([results[n].get("pred_cost", 0.0) for n in llm_names], dtype=float)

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
