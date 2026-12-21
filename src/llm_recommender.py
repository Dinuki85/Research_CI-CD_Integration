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

# Constants for detection thresholds and allowed values
LONG_METHOD_THRESHOLD: int = 20
LONG_PARAM_THRESHOLD: int = 4
DEEP_NESTING_INDENT: int = 16
MAGIC_NUMBERS_ALLOWED: set[str] = {
    "0",
    "1",
    "2",
    "3",
    "10",
    "100",
    "-1",
    "0.0",
    "1.0",
}
POOR_NAMING_ALLOWED: set[str] = {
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


def _extract_nonempty_lines(code: str) -> List[str]:
    """Return a list of non‑empty lines from the given code."""
    return [line for line in code.split("\n") if line.strip()]


def _detect_long_method(nonempty_lines: List[str]) -> int:
    """Detect if the method exceeds the long‑method line threshold."""
    return int(len(nonempty_lines) > LONG_METHOD_THRESHOLD)


def _detect_long_param_list(code: str) -> int:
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


def _detect_deep_nesting(nonempty_lines: List[str]) -> int:
    """Detect deep nesting based on indentation width."""
    if not nonempty_lines:
        return 0
    max_indent = max(len(line) - len(line.lstrip()) for line in nonempty_lines)
    return int(max_indent >= DEEP_NESTING_INDENT)


def _detect_magic_numbers(code: str) -> int:
    """Detect usage of magic numbers beyond the allowed set."""
    numbers = re.findall(r"(?<!\w)(\d+\.?\d*)(?!\w)", code)
    magic = [n for n in numbers if n not in MAGIC_NUMBERS_ALLOWED]
    return int(len(magic) > 2)


def _detect_no_docstring(code: str) -> int:
    """Detect missing module‑level docstring."""
    return int('"""' not in code and "'''" not in code)


def _detect_no_type_hints(code: str) -> int:
    """Detect absence of type hints in function signatures."""
    pattern = (
        r"->\s*\w|:\s*(str|int|float|bool|None|list|dict|tuple|Any|"
        r"Optional|List|Dict|Tuple)"
    )
    return int(not bool(re.search(pattern, code)))


def _detect_long_lines(lines: List[str]) -> int:
    """Detect any line exceeding the maximum allowed length."""
    return int(any(len(line) > 79 for line in lines))


def _detect_commented_code(lines: List[str]) -> int:
    """Detect commented‑out code fragments."""
    pattern = r"\s*#\s*(if |for |while |return |self\.|import |def |class |print\()"
    commented = [line for line in lines if re.match(pattern, line)]
    return int(len(commented) >= 1)


def _detect_poor_naming(code: str) -> int:
    """Detect poor variable naming (single‑letter names not in the allowed set)."""
    candidates = re.findall(r"\b([a-zA-Z])\s*(?:\+|-|\*|/)?=(?!=)", code)
    poor = [v for v in candidates if v.lower() not in POOR_NAMING_ALLOWED]
    return int(len(poor) > 1)


def detect_code_smells(code_str: str) -> Dict[str, int]:
    """Detect nine common code smells in a Python source string.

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
        return {name: 0 for name in SMELL_NAMES}

    code = code_str.replace("\\n", "\n")
    lines = code.split("\n")
    nonempty = _extract_nonempty_lines(code)

    smells: Dict[str, int] = {
        "long_method": _detect_long_method(nonempty),
        "long_param_list": _detect_long_param_list(code),
        "deep_nesting": _detect_deep_nesting(nonempty),
        "magic_numbers": _detect_magic_numbers(code),
        "no_docstring": _detect_no_docstring(code),
        "no_type_hints": _detect_no_type_hints(code),
        "long_lines": _detect_long_lines(lines),
        "commented_code": _detect_commented_code(lines),
        "poor_naming": _detect_poor_naming(code),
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
from typing import Dict, List, Any

# Constants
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

METRICS_PREFIXES: List[tuple[Dict[str, Any], str]] = []  # Filled in _load_models to capture globals


def _load_quality_models() -> None:
    """Load quality regressors and related artifacts.

    Populates the global dictionaries and variables:
    `_q_regressors`, `_q_scaler`, `_q_le`, `_q_stats`, `_q_meta`.
    """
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
    """Load metrics regressors and related artifacts.

    Populates the global dictionaries and variables:
    `_m_time`, `_m_tokens`, `_m_scaler`, `_m_le`, `_m_stats`, `_m_meta`.
    """
    global _m_time, _m_tokens, _m_scaler, _m_le, _m_stats, _m_meta

    # Prepare prefix mapping with the appropriate target dictionaries
    prefixes = [
        (_m_time, "metrics_time"),
        (_m_tokens, "metrics_tokens"),
    ]

    for name in METRICS_MODEL_NAMES:
        for target_dict, prefix in prefixes:
            model_path: Path = MODELS_DIR / f"{prefix}_{name}.pkl"
            if model_path.exists():
                loaded = _safe_joblib_load(model_path)
                if loaded is not None:
                    target_dict[name] = loaded

    _m_scaler = _safe_joblib_load(MODELS_DIR / "metrics_scaler.pkl")
    _m_le = _safe_joblib_load(MODELS_DIR / "metrics_label_encoder.pkl")
    _m_stats = _safe_joblib_load(MODELS_DIR / "metrics_stats.pkl")
    _m_meta = _safe_joblib_load(MODELS_DIR / "metrics_meta.pkl")


def _load_prices() -> None:
    """Load pricing information from ``price.csv`` into the global ``_prices`` dict."""
    global _prices

    prices_path: Path = SCRIPT_DIR / "price.csv"
    if not prices_path.exists():
        return

    with open(str(prices_path), newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            key: str | None = row.get("Model Family") or row.get("Model") or row.get("model")
            inp: str | None = row.get("Input") or row.get("input")
            if not key or not inp:
                continue

            numbers = re.findall(r"[0-9]+\.?[0-9]*(?:e[+-]?\d+)?", inp.strip())
            try:
                values = [float(num) for num in numbers]
                if values:
                    _prices[key.strip()] = sum(values) / len(values)
            except Exception:
                continue


def _load_models() -> None:
    """Load all model artifacts and pricing data once per process.

    This function is idempotent; subsequent calls have no effect after the first
    successful load.

    Globals Modified:
        _models_loaded, _q_regressors, _q_scaler, _q_le, _q_stats, _q_meta,
        _m_time, _m_tokens, _m_scaler, _m_le, _m_stats, _m_meta, _prices
    """
    global _models_loaded

    if _models_loaded:
        return

    _load_quality_models()
    _load_metrics_models()
    _load_prices()

    _models_loaded = True


# ── Feature engineering ──────────────────────────────────────────────────────


LONG_METHOD_THRESHOLD = 15
EPSILON = 1.0


def _structural_features(
    orig_code: str,
    refact_code: str,
    func_name: str,
    model_enc: int,
    q_stats: dict,
) -> list[float]:
    """Calculate structural features for a function.

    Args:
        orig_code: Original source code.
        refact_code: Refactored source code.
        func_name: Name of the function.
        model_enc: Model encoding identifier.
        q_stats: Dictionary with repository statistics.

    Returns:
        List of structural feature values.
    """
    orig_lines = float(count_lines(orig_code))
    long_method = int(orig_lines > LONG_METHOD_THRESHOLD)

    refact_lines = float(count_lines(refact_code))
    line_delta = orig_lines - refact_lines
    line_delta_ratio = line_delta / (orig_lines + EPSILON)

    future_import = has_future_import(refact_code)
    docstring_present = has_docstring(refact_code)
    type_hints_present = has_type_hints(refact_code)

    refact_complexity = count_keywords(refact_code)
    orig_complexity = count_keywords(orig_code)
    complexity_delta = orig_complexity - refact_complexity

    name_len = len(func_name)
    is_private = int(func_name.startswith("_") and not func_name.startswith("__"))
    is_dunder = int(func_name.startswith("__") and func_name.endswith("__"))
    is_test = int(func_name.startswith("test"))

    repo_avg = float(q_stats.get("global_repo_mean", orig_lines))
    file_avg = float(q_stats.get("global_file_mean", orig_lines))
    global_max = float(q_stats.get("global_max_lines", max(orig_lines, 1)))
    norm_line_count = orig_lines / (global_max + EPSILON)

    return [
        orig_lines,
        long_method,
        refact_lines,
        line_delta,
        line_delta_ratio,
        future_import,
        docstring_present,
        type_hints_present,
        refact_complexity,
        orig_complexity,
        complexity_delta,
        name_len,
        is_private,
        is_dunder,
        is_test,
        repo_avg,
        file_avg,
        norm_line_count,
        model_enc,
    ]


def _smell_features(orig_code: str, refact_code: str) -> list[float]:
    """Calculate code‑smell related features.

    Args:
        orig_code: Original source code.
        refact_code: Refactored source code.

    Returns:
        List of smell feature values.
    """
    orig_smells = detect_code_smells(orig_code)
    refact_smells = detect_code_smells(refact_code)

    orig_total = sum(orig_smells.values())
    refact_total = sum(refact_smells.values())
    reduction = max(0, orig_total - refact_total)
    reduction_ratio = reduction / (orig_total + EPSILON)

    agg = [orig_total, refact_total, reduction, reduction_ratio]

    orig_per = [orig_smells[name] for name in SMELL_NAMES]
    refact_per = [refact_smells[name] for name in SMELL_NAMES]
    fixed_per = [
        max(0, orig_smells[name] - refact_smells[name]) for name in SMELL_NAMES
    ]

    return agg + orig_per + refact_per + fixed_per


def quality_features(
    orig_code: str,
    refact_code: str,
    func_name: str,
    model_enc: int,
) -> np.ndarray:
    """Build 50 features (19 structural + 31 smell) for quality prediction.

    Args:
        orig_code: Original function source code.
        refact_code: Refactored function source code.
        func_name: Name of the function being analyzed.
        model_enc: Integer encoding for the model.

    Returns:
        NumPy array of shape (1, 50) containing the feature vector.
    """
    structural = _structural_features(
        orig_code, refact_code, func_name, model_enc, _q_stats
    )
    smells = _smell_features(orig_code, refact_code)
    return np.array([structural + smells], dtype=float)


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


DEFAULT_QUALITY = 5.0
DEFAULT_TIME_MS = 2000
DEFAULT_TOKENS = 500


def _encode_label(
    label_encoder: "LabelEncoder | None", label: str, fallback_index: int
) -> int:
    """Encode a label using a fitted encoder or fallback to index."""
    try:
        return int(label_encoder.transform([label])[0]) if label_encoder else fallback_index
    except Exception:
        return fallback_index


def _lookup_price(prices: dict[str, float], llm: str) -> float:
    """Return the price per token for a given LLM, handling fuzzy matches."""
    try:
        price = float(prices.get(llm, 0.0))
        if price != 0.0:
            return price
        for name, value in prices.items():
            normalized = name.lower().replace(" ", "_")
            if normalized == llm or llm in normalized or normalized in llm:
                return float(value)
    except Exception:
        pass
    return 0.0


def _normalize_array(arr: "np.ndarray") -> "np.ndarray":
    """Scale array to [0, 1]; if constant, return 0.5 for all entries."""
    range_val = arr.max() - arr.min()
    if range_val > 0:
        return (arr - arr.min()) / range_val
    return np.full_like(arr, 0.5)


def predict_all_llms(orig_code: str, func_name: str = "unknown_function") -> dict[str, dict]:
    """Predict quality, time, token usage and cost for each LLM.

    Args:
        orig_code: Original source code to evaluate.
        func_name: Name of the function being evaluated.

    Returns:
        Mapping from LLM name to a dictionary of prediction metrics, including a
        composite score.

    Raises:
        Any exception raised by underlying model loading or prediction is
        caught and default values are used instead.
    """
    _load_models()
    refact_proxy = orig_code

    models_ready = bool(_q_regressors) and _q_scaler is not None and _q_le is not None
    metrics_ready = bool(_m_time) and _m_scaler is not None and _m_le is not None

    if models_ready and _q_meta is not None:
        best_q_name = _q_meta["best_model"]
        best_q_key = best_q_name.lower().replace(" ", "_")
        q_scaled = (
            _q_stats.get("scaled_models", ["Ridge Regression", "SVR"])
            if _q_stats
            else []
        )
    else:
        best_q_name = ""
        best_q_key = ""
        q_scaled = []

    if metrics_ready and _m_meta is not None:
        best_time_key = _m_meta.get("best_time_model", "gradient_boosting").lower().replace(" ", "_")
        best_tokens_key = _m_meta.get("best_tokens_model", "gradient_boosting").lower().replace(" ", "_")
    else:
        best_time_key = ""
        best_tokens_key = ""

    results: dict[str, dict] = {}
    for llm in MODEL_ORDER:
        q_enc = _encode_label(_q_le, llm, MODEL_ORDER.index(llm))
        m_enc = _encode_label(_m_le, llm, MODEL_ORDER.index(llm))

        # Quality prediction
        if models_ready and best_q_key in _q_regressors:
            q_features = quality_features(orig_code, refact_proxy, func_name, q_enc)
            reg = _q_regressors[best_q_key]
            try:
                if _q_scaler is not None and best_q_name in q_scaled:
                    q_input = _q_scaler.transform(q_features)
                else:
                    q_input = q_features
                raw_score = reg.predict(q_input)[0]
                quality_score = float(np.clip(raw_score, 0.0, 10.0))
            except Exception:
                quality_score = DEFAULT_QUALITY
        else:
            quality_score = DEFAULT_QUALITY

        # Time and token predictions
        if metrics_ready:
            m_features = metrics_features(orig_code, refact_proxy, func_name, m_enc)
            time_reg = _m_time.get(best_time_key)
            tokens_reg = _m_tokens.get(best_tokens_key)
            if time_reg and tokens_reg:
                try:
                    pred_time_ms = int(np.expm1(time_reg.predict(m_features)[0]))
                    pred_tokens = int(np.expm1(tokens_reg.predict(m_features)[0]))
                except Exception:
                    pred_time_ms = DEFAULT_TIME_MS
                    pred_tokens = DEFAULT_TOKENS
            else:
                pred_time_ms = DEFAULT_TIME_MS
                pred_tokens = DEFAULT_TOKENS
        else:
            pred_time_ms = DEFAULT_TIME_MS
            pred_tokens = DEFAULT_TOKENS

        # Cost calculation
        price_per_token = _lookup_price(_prices, llm)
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

    composite = (
        0.50 * _normalize_array(scores)
        + 0.20 * (1.0 - _normalize_array(costs))
        + 0.20 * (1.0 - _normalize_array(times))
        + 0.10 * (1.0 - _normalize_array(tokens))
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
