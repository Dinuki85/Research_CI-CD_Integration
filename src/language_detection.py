import os
import sys
import joblib
from pathlib import Path
from scipy.sparse import hstack, csr_matrix

import os
import sys
from pathlib import Path
from typing import Set, Tuple, List

import joblib
from scipy.sparse import csr_matrix, hstack

# Constants
MODEL_REL_PATH = Path("models/best_language_classifier.joblib")
VALID_EXTENSIONS = {".py", ".java", ".cs", ".js", ".php"}
PYTHON_LANGUAGE = "python"
PYTHON_FILES_LIST = "python_files.txt"


def _load_model(model_path: Path) -> Tuple[object, object, object, List[str]]:
    """Load the serialized language‑classifier bundle.

    Args:
        model_path: Path to the ``.joblib`` file containing the model bundle.

    Returns:
        A tuple ``(model, tfidf_char, tfidf_word, class_names)`` extracted from the bundle.

    Raises:
        FileNotFoundError: If ``model_path`` does not exist.
    """
    bundle = joblib.load(model_path)
    return bundle["model"], bundle["tfidf_char"], bundle["tfidf_word"], bundle["class_names"]


def _is_hidden(path: Path) -> bool:
    """Return ``True`` if any part of ``path`` is a hidden directory/file."""
    return any(part.startswith(".") for part in path.parts)


def _should_process(path: Path) -> bool:
    """Determine whether ``path`` should be examined for language detection."""
    return (
        path.is_file()
        and not _is_hidden(path)
        and "models" not in path.parts
        and path.suffix.lower() in VALID_EXTENSIONS
    )


def _predict_language(
    file_path: Path,
    model: object,
    tfidf_char: object,
    tfidf_word: object,
    class_names: List[str],
) -> Tuple[bool, str]:
    """Predict the programming language of ``file_path``.

    Args:
        file_path: Path to the source file.
        model: Trained classifier.
        tfidf_char: Character‑level TF‑IDF transformer.
        tfidf_word: Word‑level TF‑IDF transformer.
        class_names: Mapping from numeric label to language name.

    Returns:
        A tuple ``(is_python, predicted_language)`` where ``is_python`` is ``True`` if the
        predicted language is Python (case‑insensitive) and ``predicted_language`` is the
        raw prediction string.
    """
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()

    line_count = len(content.splitlines())
    combined = f"{file_path.name.lower()}  {content}"

    x_char = tfidf_char.transform([combined])
    x_word = tfidf_word.transform([combined])
    x_lines = csr_matrix([[float(line_count)]])

    if hasattr(model, "n_features_in_") and model.n_features_in_ == x_char.shape[1] + x_word.shape[1]:
        features = hstack([x_char, x_word])
    else:
        features = hstack([x_char, x_word, x_lines])

    pred_label = model.predict(features)[0]
    prediction = class_names[pred_label]

    is_python = str(prediction).lower() == PYTHON_LANGUAGE
    return is_python, str(prediction)


def _write_python_file_list(python_files: List[str]) -> None:
    """Write the list of detected Python files to ``PYTHON_FILES_LIST``."""
    with open(PYTHON_FILES_LIST, "w", encoding="utf-8") as pf:
        for path in python_files:
            pf.write(f"{path}\n")


def _append_to_github_output(lines: List[str]) -> None:
    """Append ``lines`` to the file referenced by the ``GITHUB_OUTPUT`` environment variable."""
    github_output = os.environ.get("GITHUB_OUTPUT")
    if not github_output:
        return
    with open(github_output, "a", encoding="utf-8") as f:
        for line in lines:
            f.write(f"{line}\n")


def main() -> None:
    """Detect programming languages in the repository and decide whether to continue.

    The function loads a pre‑trained language classifier, scans source files, and
    determines if the repository contains Python files exclusively, mixed with
    other languages, or none at all. It writes auxiliary files and updates the
    GitHub Actions output accordingly.

    Exits:
        * ``sys.exit(1)`` when the model file is missing or when only non‑Python
          languages are detected.
    """
    if not MODEL_REL_PATH.exists():
        print(f"Model not found at {MODEL_REL_PATH}")
        sys.exit(1)

    print("Loading language classifier bundle...")
    model, tfidf_char, tfidf_word, class_names = _load_model(MODEL_REL_PATH)

    python_detected = False
    other_language_detected = False
    detected_other_languages: Set[str] = set()
    python_files: List[str] = []

    print("Scanning files for language detection...")
    for file_path in Path(".").rglob("*"):
        if not _should_process(file_path):
            continue
        try:
            is_python, prediction = _predict_language(
                file_path, model, tfidf_char, tfidf_word, class_names
            )
            if is_python:
                python_detected = True
                python_files.append(str(file_path))
            else:
                other_language_detected = True
                detected_other_languages.add(prediction)
                print(f"Detected other language ({prediction}) in file: {file_path}")
        except Exception as e:  # pragma: no cover
            print(f"Error processing {file_path}: {e}")

    langs = ", ".join(detected_other_languages)

    if other_language_detected and python_detected:
        print(f"Mixed repo detected. Non-Python languages found: {langs}")
        print(f"Proceeding with {len(python_files)} Python file(s) only. Skipping: {langs}")
        _write_python_file_list(python_files)
        _append_to_github_output(
            [
                "proceed=true",
                "python_only_mode=true",
                f"skipped_languages={langs}",
            ]
        )
    elif other_language_detected:
        print(f"Non-Python language detected ({langs}). No Python files found. Stopping system.")
        _append_to_github_output(
            [
                "proceed=false",
                f"detected_languages={langs}",
            ]
        )
        sys.exit(1)
    elif python_detected:
        print("Only Python files detected. Proceeding...")
        _append_to_github_output(["proceed=true"])
    else:
        print("No readable source files found.")
        _append_to_github_output(["proceed=false"])


if __name__ == "__main__":
    main()

if __name__ == "__main__":
    main()
