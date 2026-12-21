import os
import sys
import joblib
from pathlib import Path
from scipy.sparse import hstack, csr_matrix

import os
import sys
from pathlib import Path
from typing import List, Set, Tuple, Dict, Any

import joblib
from scipy.sparse import csr_matrix, hstack

MODEL_PATH = Path("models/best_language_classifier.joblib")
VALID_EXTENSIONS = {".py", ".java", ".cs", ".js", ".php"}
GITHUB_OUTPUT_ENV = "GITHUB_OUTPUT"
PYTHON_FILES_LIST = "python_files.txt"


def load_model_bundle(model_path: Path) -> Tuple[Any, Any, Any, List[str]]:
    """Load the language classifier model bundle.

    Args:
        model_path: Path to the joblib file containing the model bundle.

    Returns:
        A tuple containing the model, character TF‑IDF transformer,
        word TF‑IDF transformer, and list of class names.

    Raises:
        FileNotFoundError: If the model file does not exist.
    """
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}")

    bundle = joblib.load(model_path)
    return (
        bundle["model"],
        bundle["tfidf_char"],
        bundle["tfidf_word"],
        bundle["class_names"],
    )


def predict_language(
    file_path: Path,
    content: str,
    model: Any,
    tfidf_char: Any,
    tfidf_word: Any,
    class_names: List[str],
) -> str:
    """Predict the programming language of a file.

    Args:
        file_path: Path to the source file.
        content: Text content of the file.
        model: Trained classifier model.
        tfidf_char: Character level TF‑IDF transformer.
        tfidf_word: Word level TF‑IDF transformer.
        class_names: Mapping from numeric label to language name.

    Returns:
        Predicted language name.
    """
    line_count = len(content.splitlines())
    combined = f"{file_path.name.lower()}  {content}"
    x_char = tfidf_char.transform([combined])
    x_word = tfidf_word.transform([combined])
    x_lines = csr_matrix([[float(line_count)]])

    if hasattr(model, "n_features_in_") and model.n_features_in_ == x_char.shape[1] + x_word.shape[1]:
        features = hstack([x_char, x_word])
    else:
        features = hstack([x_char, x_word, x_lines])

    label_index = model.predict(features)[0]
    return str(class_names[label_index])


def write_python_file_list(python_files: List[str]) -> None:
    """Write the list of detected Python files to a text file.

    Args:
        python_files: List of file paths as strings.
    """
    with open(PYTHON_FILES_LIST, "w", encoding="utf-8") as pf:
        for path in python_files:
            pf.write(f"{path}\n")


def update_github_output(pairs: Dict[str, str]) -> None:
    """Append key‑value pairs to the GitHub Actions output file.

    Args:
        pairs: Mapping of output variable names to their string values.
    """
    output_path = os.environ.get(GITHUB_OUTPUT_ENV)
    if not output_path:
        return
    with open(output_path, "a", encoding="utf-8") as f:
        for key, value in pairs.items():
            f.write(f"{key}={value}\n")


def scan_repository(
    model: Any,
    tfidf_char: Any,
    tfidf_word: Any,
    class_names: List[str],
) -> Tuple[bool, bool, Set[str], List[str]]:
    """Walk the repository and detect languages.

    Args:
        model: Trained classifier model.
        tfidf_char: Character level TF‑IDF transformer.
        tfidf_word: Word level TF‑IDF transformer.
        class_names: Mapping from numeric label to language name.

    Returns:
        A tuple containing:
            - python_detected (bool)
            - other_language_detected (bool)
            - set of other language names detected
            - list of Python file paths
    """
    python_detected = False
    other_language_detected = False
    other_languages: Set[str] = set()
    python_files: List[str] = []

    for file_path in Path(".").rglob("*"):
        if not file_path.is_file():
            continue
        if any(part.startswith(".") for part in file_path.parts):
            continue
        if "models" in file_path.parts:
            continue
        if file_path.suffix.lower() not in VALID_EXTENSIONS:
            continue

        try:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
            prediction = predict_language(
                file_path, content, model, tfidf_char, tfidf_word, class_names
            )
            if prediction.lower() == "python":
                python_detected = True
                python_files.append(str(file_path))
            else:
                other_language_detected = True
                other_languages.add(prediction)
                print(f"Detected other language ({prediction}) in file: {file_path}")
        except Exception as e:
            print(f"Error processing {file_path}: {e}")

    return python_detected, other_language_detected, other_languages, python_files


def main() -> None:
    """Entry point for language detection and GitHub Actions output handling."""
    try:
        model, tfidf_char, tfidf_word, class_names = load_model_bundle(MODEL_PATH)
    except FileNotFoundError as e:
        print(e)
        sys.exit(1)

    print("Scanning files for language detection...")
    (
        python_detected,
        other_language_detected,
        other_languages,
        python_files,
    ) = scan_repository(model, tfidf_char, tfidf_word, class_names)

    langs_str = ", ".join(other_languages)

    if other_language_detected and python_detected:
        print(f"Mixed repo detected. Non-Python languages found: {langs_str}")
        print(f"Proceeding with {len(python_files)} Python file(s) only. Skipping: {langs_str}")
        write_python_file_list(python_files)
        update_github_output(
            {
                "proceed": "true",
                "python_only_mode": "true",
                "skipped_languages": langs_str,
            }
        )
    elif other_language_detected:
        print(f"Non-Python language detected ({langs_str}). No Python files found. Stopping system.")
        update_github_output(
            {
                "proceed": "false",
                "detected_languages": langs_str,
            }
        )
        sys.exit(1)
    elif python_detected:
        print("Only Python files detected. Proceeding...")
        update_github_output({"proceed": "true"})
    else:
        print("No readable source files found.")
        update_github_output({"proceed": "false"})


if __name__ == "__main__":
    main()

if __name__ == "__main__":
    main()
