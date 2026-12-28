import os
import sys
import joblib
from pathlib import Path
from scipy.sparse import hstack, csr_matrix

import os
import sys
from pathlib import Path
from typing import List, Set, Tuple, Optional

import joblib
from scipy.sparse import csr_matrix, hstack

MODEL_PATH = Path("models/best_language_classifier.joblib")
VALID_EXTENSIONS = {".py", ".java", ".cs", ".js", ".php"}
PYTHON_ONLY_MODE = "python_only_mode"
PROCEED_KEY = "proceed"


def load_model() -> Tuple[object, object, object, List[str]]:
    """Load the language classifier model bundle.

    Returns:
        A tuple containing the model, character-level TF‑IDF transformer,
        word-level TF‑IDF transformer, and the list of class names.

    Raises:
        SystemExit: If the model file does not exist.
    """
    if not MODEL_PATH.exists():
        print(f"Model not found at {MODEL_PATH}")
        sys.exit(1)

    print("Loading language classifier bundle...")
    bundle = joblib.load(MODEL_PATH)
    return (
        bundle["model"],
        bundle["tfidf_char"],
        bundle["tfidf_word"],
        bundle["class_names"],
    )


def is_valid_source(file_path: Path) -> bool:
    """Determine whether a file should be processed.

    Args:
        file_path: Path to the file.

    Returns:
        True if the file is a regular file, not hidden, not inside a
        'models' directory, and has a supported extension.
    """
    if not file_path.is_file():
        return False
    if any(part.startswith(".") for part in file_path.parts):
        return False
    if "models" in file_path.parts:
        return False
    return file_path.suffix.lower() in VALID_EXTENSIONS


def predict_language(
    file_path: Path,
    content: str,
    model: object,
    tfidf_char: object,
    tfidf_word: object,
    class_names: List[str],
) -> str:
    """Predict the programming language of a file.

    Args:
        file_path: Path to the file (used for filename feature).
        content: Full text content of the file.
        model: Trained classifier.
        tfidf_char: Character‑level TF‑IDF transformer.
        tfidf_word: Word‑level TF‑IDF transformer.
        class_names: Mapping from numeric label to language name.

    Returns:
        Predicted language name.
    """
    lines = len(content.splitlines())
    combined = f"{file_path.name.lower()}  {content}"
    x_char = tfidf_char.transform([combined])
    x_word = tfidf_word.transform([combined])
    x_lines = csr_matrix([[float(lines)]])

    if hasattr(model, "n_features_in_") and model.n_features_in_ == x_char.shape[1] + x_word.shape[1]:
        X = hstack([x_char, x_word])
    else:
        X = hstack([x_char, x_word, x_lines])

    pred_label = model.predict(X)[0]
    return class_names[pred_label]


def scan_repository(
    model: object,
    tfidf_char: object,
    tfidf_word: object,
    class_names: List[str],
) -> Tuple[bool, bool, Set[str], List[str]]:
    """Walk the repository and detect languages.

    Returns:
        A tuple:
            - python_detected: True if any Python file is found.
            - other_language_detected: True if any non‑Python language is found.
            - other_languages: Set of detected non‑Python language names.
            - python_file_paths: List of paths (as strings) of Python files.
    """
    python_detected = False
    other_language_detected = False
    other_languages: Set[str] = set()
    python_file_paths: List[str] = []

    print("Scanning files for language detection...")
    for file_path in Path(".").rglob("*"):
        if not is_valid_source(file_path):
            continue

        try:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
            prediction = predict_language(
                file_path, content, model, tfidf_char, tfidf_word, class_names
            )
            if prediction.lower() == "python":
                python_detected = True
                python_file_paths.append(str(file_path))
            else:
                other_language_detected = True
                other_languages.add(str(prediction))
                print(f"Detected other language ({prediction}) in file: {file_path}")
        except Exception as e:
            print(f"Error processing {file_path}: {e}")

    return python_detected, other_language_detected, other_languages, python_file_paths


def write_python_file_list(python_files: List[str]) -> None:
    """Write the list of Python file paths to 'python_files.txt'."""
    with open("python_files.txt", "w", encoding="utf-8") as pf:
        for path in python_files:
            pf.write(f"{path}\n")


def update_github_output(pairs: List[Tuple[str, str]]) -> None:
    """Append key/value pairs to the GitHub Actions output file if set."""
    github_output = os.environ.get("GITHUB_OUTPUT")
    if not github_output:
        return
    with open(github_output, "a", encoding="utf-8") as f:
        for key, value in pairs:
            f.write(f"{key}={value}\n")


def main() -> None:
    """Entry point for language detection and decision making.

    Detects whether a repository contains Python files, other languages,
    or a mixture, and writes appropriate signals for downstream CI steps.
    """
    model, tfidf_char, tfidf_word, class_names = load_model()
    (
        python_detected,
        other_language_detected,
        other_languages,
        python_files,
    ) = scan_repository(model, tfidf_char, tfidf_word, class_names)

    langs_str = ", ".join(other_languages)

    if other_language_detected and python_detected:
        print(f"Mixed repo detected. Non-Python languages found: {langs_str}")
        print(
            f"Proceeding with {len(python_files)} Python file(s) only. Skipping: {langs_str}"
        )
        write_python_file_list(python_files)
        update_github_output(
            [
                (PROCEED_KEY, "true"),
                (PYTHON_ONLY_MODE, "true"),
                ("skipped_languages", langs_str),
            ]
        )
    elif other_language_detected:
        print(
            f"Non-Python language detected ({langs_str}). No Python files found. Stopping system."
        )
        update_github_output(
            [(PROCEED_KEY, "false"), ("detected_languages", langs_str)]
        )
        sys.exit(1)
    elif python_detected:
        print("Only Python files detected. Proceeding...")
        update_github_output([(PROCEED_KEY, "true")])
    else:
        print("No readable source files found.")
        update_github_output([(PROCEED_KEY, "false")])


if __name__ == "__main__":
    main()

if __name__ == "__main__":
    main()
