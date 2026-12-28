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


_MAX_METHOD_LINES = 20
_MAX_PARAMS = 4
_INDENT_THRESHOLD = 16
_MAX_LINE_LENGTH = 79
_ALLOWED_MAGIC_NUMBERS = {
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
_ALLOWED_SINGLE_CHAR_VARS = {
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
_SMELL_KEYS = [
    "long_method",
    "long_param_list",
    "deep_nesting",
    "magic_numbers",
    "no_docstring",
    "no_type_hints",
    "long_lines",
    "commented_code",
    "poor_naming",
]


def _prepare_code(code_str: str) -> List[str]:
    """Normalize line endings and split into a list of lines."""
    normalized = code_str.replace("\\n", "\n")
    return normalized.split("\n")


def _nonempty_lines(lines: List[str]) -> List[str]:
    """Return lines that contain non‑whitespace characters."""
    return [line for line in lines if line.strip()]


def _detect_long_method(nonempty: List[str]) -> int:
    return int(len(nonempty) > _MAX_METHOD_LINES)


def _detect_long_param_list(code: str) -> int:
    match = re.search(r"def\s+\w+\s*\(([^)]*)\)", code)
    if not match:
        return 0
    params = [
        p.strip()
        for p in match.group(1).split(",")
        if p.strip() and p.strip() not in ("self", "cls")
    ]
    return int(len(params) > _MAX_PARAMS)


def _detect_deep_nesting(nonempty: List[str]) -> int:
    if not nonempty:
        return 0
    max_indent = max(len(line) - len(line.lstrip()) for line in nonempty)
    return int(max_indent >= _INDENT_THRESHOLD)


def _detect_magic_numbers(code: str) -> int:
    numbers = re.findall(r"(?<!\w)(\d+\.?\d*)(?!\w)", code)
    magic = [n for n in numbers if n not in _ALLOWED_MAGIC_NUMBERS]
    return int(len(magic) > 2)


def _detect_no_docstring(code: str) -> int:
    return int('"""' not in code and "'''" not in code)


def _detect_no_type_hints(code: str) -> int:
    pattern = (
        r"->\s*\w|:\s*(str|int|float|bool|None|list|dict|tuple|Any|Optional|List|Dict|Tuple)"
    )
    return int(not bool(re.search(pattern, code)))


def _detect_long_lines(lines: List[str]) -> int:
    return int(any(len(line) > _MAX_LINE_LENGTH for line in lines))


def _detect_commented_code(lines: List[str]) -> int:
    commented = [
        line
        for line in lines
        if re.match(
            r"\s*#\s*(if |for |while |return |self\.|import |def |class |print\()", line
        )
    ]
    return int(len(commented) >= 1)


def _detect_poor_naming(code: str) -> int:
    candidates = re.findall(r"\b([a-zA-Z])\s*(?:\+|-|\*|\/)?=(?!=)", code)
    poor = [v for v in candidates if v.lower() not in _ALLOWED_SINGLE_CHAR_VARS]
    return int(len(poor) > 1)


def detect_code_smells(code_str: str) -> Dict[str, int]:
    """Detect nine common code smells in a Python source string.

    Args:
        code_str: The source code to analyse.

    Returns:
        A dictionary mapping each smell name to ``1`` if the smell is present,
        otherwise ``0``. The keys are:
        ``long_method``, ``long_param_list``, ``deep_nesting``,
        ``magic_numbers``, ``no_docstring``, ``no_type_hints``,
        ``long_lines``, ``commented_code``, ``poor_naming``.

    Raises:
        TypeError: If ``code_str`` is not a string.
    """
    if not isinstance(code_str, str):
        raise TypeError("code_str must be a string")
    if len(code_str.strip()) < 5:
        return {key: 0 for key in _SMELL_KEYS}

    lines = _prepare_code(code_str)
    nonempty = _nonempty_lines(lines)
    code = "\n".join(lines)

    return {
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
from typing import Dict, Any, List, Optional

# Constants for model filenames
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


def _load_quality_regressors() -> None:
    """Load quality regressors and related artifacts."""
    for name in QUALITY_REGRESSOR_NAMES:
        file_path: Path = MODELS_DIR / f"quality_{name}.pkl"
        if not file_path.exists():
            continue
        model = _safe_joblib_load(file_path)
        if model is not None:
            _q_regressors[name] = model

    global _q_scaler, _q_le, _q_stats, _q_meta
    _q_scaler = _safe_joblib_load(MODELS_DIR / "quality_scaler.pkl")
    _q_le = _safe_joblib_load(MODELS_DIR / "quality_label_encoder.pkl")
    _q_stats = _safe_joblib_load(MODELS_DIR / "quality_stats.pkl")
    _q_meta = _safe_joblib_load(MODELS_DIR / "quality_meta.pkl")


def _load_metrics_regressors() -> None:
    """Load metrics regressors for time and token models."""
    global _m_scaler, _m_le, _m_stats, _m_meta
    prefixes: List[tuple[Dict[str, Any], str]] = [
        (_m_time, "metrics_time"),
        (_m_tokens, "metrics_tokens"),
    ]

    for name in METRICS_REGRESSOR_NAMES:
        for container, prefix in prefixes:
            file_path: Path = MODELS_DIR / f"{prefix}_{name}.pkl"
            if not file_path.exists():
                continue
            model = _safe_joblib_load(file_path)
            if model is not None:
                container[name] = model

    _m_scaler = _safe_joblib_load(MODELS_DIR / "metrics_scaler.pkl")
    _m_le = _safe_joblib_load(MODELS_DIR / "metrics_label_encoder.pkl")
    _m_stats = _safe_joblib_load(MODELS_DIR / "metrics_stats.pkl")
    _m_meta = _safe_joblib_load(MODELS_DIR / "metrics_meta.pkl")


def _parse_price_row(row: Dict[str, str]) -> Optional[float]:
    """Extract a numeric price from a CSV row.

    Args:
        row: Mapping representing a CSV row.

    Returns:
        The average of numeric values found in the input field, or None if
        parsing fails.
    """
    key = row.get("Model Family") or row.get("Model") or row.get("model")
    inp = row.get("Input") or row.get("input")
    if not key or not inp:
        return None

    numbers = re.findall(r"[0-9]+\.?[0-9]*(?:e[+-]?\d+)?", str(inp).strip())
    try:
        values = [float(num) for num in numbers]
        return sum(values) / len(values) if values else None
    except Exception:
        return None


def _load_prices() -> None:
    """Load pricing information from CSV into the global _prices dict."""
    prices_path: Path = SCRIPT_DIR / "price.csv"
    if not prices_path.exists():
        return

    with open(str(prices_path), newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            price = _parse_price_row(row)
            if price is None:
                continue
            key = (row.get("Model Family") or row.get("Model") or row.get("model")).strip()
            _prices[key] = price


def _load_models() -> None:
    """Load all machine‑learning models, scalers, encoders, and price data.

    This function populates a set of global variables with deserialized objects
    from the ``MODELS_DIR`` directory and a price CSV located in ``SCRIPT_DIR``.
    It is safe to call multiple times; subsequent calls are no‑ops.

    Raises:
        Any exception raised by ``_safe_joblib_load`` or file I/O operations.
    """
    global _models_loaded
    if _models_loaded:
        return

    _load_quality_regressors()
    _load_metrics_regressors()
    _load_prices()

    _models_loaded = True


# ── Feature engineering ──────────────────────────────────────────────────────


import numpy as np
from typing import List, Dict

# Constants
LONG_METHOD_THRESHOLD: int = 15
DIVISOR_OFFSET: int = 1

def _compute_structural_features(
    original_code: str,
    refactored_code: str,
    function_name: str,
    model_encoding: int,
    q_stats: Dict[str, float],
) -> List[float]:
    """Calculate structural features for a function.

    Args:
        original_code: Source code of the original function.
        refactored_code: Source code after refactoring.
        function_name: Name of the function being analyzed.
        model_encoding: Integer encoding used by the model.
        q_stats: Dictionary with repository statistics.

    Returns:
        List of 19 numeric structural features.
    """
    original_line_count = float(count_lines(original_code))
    long_method_flag = int(original_line_count > LONG_METHOD_THRESHOLD)

    refactored_line_count = float(count_lines(refactored_code))
    line_delta = original_line_count - refactored_line_count
    line_delta_ratio = line_delta / (original_line_count + DIVISOR_OFFSET)

    has_future_imp = int(has_future_import(refactored_code))
    has_doc = int(has_docstring(refactored_code))
    has_type = int(has_type_hints(refactored_code))

    refact_complexity = count_keywords(refactored_code)
    original_complexity = count_keywords(original_code)
    complexity_delta = original_complexity - refact_complexity

    function_name_len = len(str(function_name))
    is_private = int(str(function_name).startswith("_") and not str(function_name).startswith("__"))
    is_dunder = int(str(function_name).startswith("__") and str(function_name).endswith("__"))
    is_test = int(str(function_name).startswith("test"))

    repo_avg = float(q_stats.get("global_repo_mean", original_line_count))
    file_avg = float(q_stats.get("global_file_mean", original_line_count))
    global_max = float(q_stats.get("global_max_lines", max(original_line_count, 1)))
    normalized_line_count = original_line_count / (global_max + DIVISOR_OFFSET)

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
        function_name_len,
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
    """Calculate smell‑related features for a function.

    Args:
        original_code: Source code of the original function.
        refactored_code: Source code after refactoring.

    Returns:
        List of 31 numeric smell features.
    """
    original_smells = detect_code_smells(original_code)
    refactored_smells = detect_code_smells(refactored_code)

    original_smell_count = sum(original_smells.values())
    refactored_smell_count = sum(refactored_smells.values())
    smell_reduction = max(0, original_smell_count - refactored_smell_count)
    smell_reduction_ratio = smell_reduction / (original_smell_count + DIVISOR_OFFSET)

    aggregate = [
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

    return aggregate + original_per + refactored_per + fixed_per


def quality_features(
    original_code: str,
    refactored_code: str,
    function_name: str,
    model_encoding: int,
) -> np.ndarray:
    """Build a 50‑dimensional feature vector for quality prediction.

    Args:
        original_code: The original function source code.
        refactored_code: The refactored function source code.
        function_name: Name of the function being analyzed.
        model_encoding: Integer encoding representing the model configuration.

    Returns:
        A NumPy array of shape (1, 50) containing float‑type features.

    Raises:
        KeyError: If required repository statistics are missing from `_q_stats`.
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


import numpy as np
from typing import Any, Dict, List

DEFAULT_QUALITY = 5.0
DEFAULT_TIME_MS = 2000
DEFAULT_TOKENS = 500


def _encode_model(
    model_name: str,
    label_encoder: Any,
    fallback_order: List[str],
) -> int:
    """Encode a model name using a label encoder or fallback order."""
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
    enc: int,
    models_available: bool,
    best_q_safe: str,
    q_regressors: Dict[str, Any],
    q_scaler: Any,
    q_scaled_models: List[str],
    q_meta_name: str,
) -> float:
    """Return a quality score between 0 and 10."""
    if not (models_available and best_q_safe in q_regressors):
        return DEFAULT_QUALITY

    features = quality_features(orig_code, refact_proxy, func_name, enc)
    reg = q_regressors[best_q_safe]

    try:
        if q_scaler is not None and q_meta_name in q_scaled_models:
            features = q_scaler.transform(features)
        score = float(np.clip(reg.predict(features)[0], 0.0, 10.0))
    except Exception:
        score = DEFAULT_QUALITY
    return score


def _predict_metrics(
    orig_code: str,
    refact_proxy: str,
    func_name: str,
    enc: int,
    metrics_available: bool,
    time_reg: Any,
    tokens_reg: Any,
    m_features_func: Any,
) -> tuple[int, int]:
    """Return predicted time (ms) and token count."""
    if not metrics_available:
        return DEFAULT_TIME_MS, DEFAULT_TOKENS

    features = m_features_func(orig_code, refact_proxy, func_name, enc)

    if time_reg is None or tokens_reg is None:
        return DEFAULT_TIME_MS, DEFAULT_TOKENS

    try:
        time_ms = int(np.expm1(time_reg.predict(features)[0]))
        tokens = int(np.expm1(tokens_reg.predict(features)[0]))
    except Exception:
        time_ms = DEFAULT_TIME_MS
        tokens = DEFAULT_TOKENS
    return time_ms, tokens


def _price_per_token(model_name: str, prices: Dict[str, Any]) -> float:
    """Lookup price per token for a model, handling fuzzy matches."""
    try:
        price = float(prices.get(model_name, 0.0))
        if price != 0.0:
            return price
        for key, value in prices.items():
            key_norm = key.lower().replace(" ", "_")
            if key_norm == model_name or model_name in key_norm or key_norm in model_name:
                return float(value)
    except Exception:
        pass
    return 0.0


def _normalize_array(arr: np.ndarray) -> np.ndarray:
    """Scale array to [0, 1]; return 0.5 if constant."""
    rng = arr.max() - arr.min()
    if rng > 0:
        return (arr - arr.min()) / rng
    return np.full_like(arr, 0.5, dtype=float)


def predict_all_llms(
    orig_code: str,
    func_name: str = "unknown_function",
) -> Dict[str, Dict[str, Any]]:
    """Predict quality, time, tokens, cost and composite score for each LLM.

    Args:
        orig_code: Original source code to evaluate.
        func_name: Name of the function being refactored.

    Returns:
        Mapping from LLM name to a dictionary of prediction metrics.

    Raises:
        None.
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
        best_time_name = _m_meta.get("best_time_model", "gradient_boosting").lower().replace(" ", "_")
        best_tokens_name = _m_meta.get("best_tokens_model", "gradient_boosting").lower().replace(" ", "_")
    else:
        best_time_name = ""
        best_tokens_name = ""

    results: Dict[str, Dict[str, Any]] = {}
    for llm in MODEL_ORDER:
        q_enc = _encode_model(llm, _q_le, MODEL_ORDER)
        m_enc = _encode_model(llm, _m_le, MODEL_ORDER)

        quality = _predict_quality(
            orig_code,
            refact_proxy,
            func_name,
            q_enc,
            models_available,
            best_q_safe,
            _q_regressors,
            _q_scaler,
            q_scaled_models,
            best_q_name,
        )

        time_ms, tokens = _predict_metrics(
            orig_code,
            refact_proxy,
            func_name,
            m_enc,
            metrics_available,
            _m_time.get(best_time_name),
            _m_tokens.get(best_tokens_name),
            metrics_features,
        )

        price = _price_per_token(llm, _prices)

        results[llm] = {
            "quality_score": quality,
            "pred_time_ms": time_ms,
            "pred_tokens": tokens,
            "pred_cost": float(tokens) * price,
            "price_per_token": price,
            "openrouter_slug": OPENROUTER_MODEL_MAP.get(llm, llm),
            "display_name": MODEL_DISPLAY.get(llm, llm),
        }

    llm_names = list(results.keys())
    scores = np.array([results[l]["quality_score"] for l in llm_names], dtype=float)
    times = np.array([results[l]["pred_time_ms"] for l in llm_names], dtype=float)
    tokens_arr = np.array([results[l]["pred_tokens"] for l in llm_names], dtype=float)
    costs = np.array([results[l].get("pred_cost", 0.0) for l in llm_names], dtype=float)

    norm_scores = _normalize_array(scores)
    norm_costs = _normalize_array(costs)
    norm_times = _normalize_array(times)
    norm_tokens = _normalize_array(tokens_arr)

    composite = (
        0.50 * norm_scores
        + 0.20 * (1.0 - norm_costs)
        + 0.20 * (1.0 - norm_times)
        + 0.10 * (1.0 - norm_tokens)
    ) * 100.0

    for idx, llm in enumerate(llm_names):
        results[llm]["composite"] = float(composite[idx])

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
