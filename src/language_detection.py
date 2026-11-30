import os
import sys
import joblib
from pathlib import Path
from scipy.sparse import hstack, csr_matrix

import os
import sys
from pathlib import Path
from typing import List, Set, Tuple

import joblib
from scipy.sparse import csr_matrix, hstack

MODEL_REL_PATH = Path("models/best_language_classifier.joblib")
VALID_EXTENSIONS = {".py", ".java", ".cs", ".js", ".php"}
PYTHON_LANGUAGE = "python"


def load_model_bundle(model_path: Path) -> Tuple[object, object, object, List[str]]:
    """Load the machine‑learning model bundle.

    Args:
        model_path: Path to the joblib file containing the model and vectorizers.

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


def is_valid_source_file(file_path: Path) -> bool:
    """Determine whether a file should be processed.

    Skips hidden directories, the models directory, and files with unsupported extensions.

    Args:
        file_path: Path object representing a file.

    Returns:
        True if the file is a readable source file, False otherwise.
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
    tfidf_char,
    tfidf_word,
    model,
    class_names: List[str],
) -> str:
    """Predict the programming language of a file's content.

    Args:
        file_path: Path to the file (used for filename feature).
        content: Full text content of the file.
        tfidf_char: Character‑level TF‑IDF transformer.
        tfidf_word: Word‑level TF‑IDF transformer.
        model: Trained classifier.
        class_names: Mapping from numeric label to language name.

    Returns:
        Predicted language name as a string.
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
    return str(class_names[pred_label])


def write_python_file_list(python_files: List[str], output_path: Path = Path("python_files.txt")) -> None:
    """Write the list of detected Python file paths to a text file."""
    with output_path.open("w", encoding="utf-8") as pf:
        for path in python_files:
            pf.write(f"{path}\n")


def append_github_output(lines: List[str]) -> None:
    """Append key‑value pairs to the GitHub Actions output file if defined."""
    github_output = os.environ.get("GITHUB_OUTPUT")
    if not github_output:
        return
    with open(github_output, "a", encoding="utf-8") as f:
        for line in lines:
            f.write(f"{line}\n")


def main() -> None:
    """Detect programming languages in the repository and decide pipeline actions.

    The script loads a pre‑trained language classifier, scans source files,
    reports detected languages, and writes GitHub Action outputs accordingly.
    """
    try:
        model, tfidf_char, tfidf_word, class_names = load_model_bundle(MODEL_REL_PATH)
    except FileNotFoundError as e:
        print(e)
        sys.exit(1)

    python_detected = False
    other_language_detected = False
    detected_other_languages: Set[str] = set()
    python_files: List[str] = []

    for file_path in Path(".").rglob("*"):
        if not is_valid_source_file(file_path):
            continue

        try:
            content = file_path.read_text(encoding="utf-8")
            prediction = predict_language(
                file_path,
                content,
                tfidf_char,
                tfidf_word,
                model,
                class_names,
            )
            if prediction.lower() == PYTHON_LANGUAGE:
                python_detected = True
                python_files.append(str(file_path))
            else:
                other_language_detected = True
                detected_other_languages.add(str(prediction))
                print(f"Detected other language ({prediction}) in file: {file_path}")
        except Exception as e:
            print(f"Error processing {file_path}: {e}")

    langs = ", ".join(detected_other_languages)

    if other_language_detected and python_detected:
        print(f"Mixed repo detected. Non-Python languages found: {langs}")
        print(f"Proceeding with {len(python_files)} Python file(s) only. Skipping: {langs}")
        write_python_file_list(python_files)
        append_github_output(
            [
                "proceed=true",
                "python_only_mode=true",
                f"skipped_languages={langs}",
            ]
        )
    elif other_language_detected:
        print(f"Non-Python language detected ({langs}). No Python files found. Stopping system.")
        append_github_output(
            [
                "proceed=false",
                f"detected_languages={langs}",
            ]
        )
        sys.exit(1)
    elif python_detected:
        print("Only Python files detected. Proceeding...")
        append_github_output(["proceed=true"])
    else:
        print("No readable source files found.")
        append_github_output(["proceed=false"])


if __name__ == "__main__":
    main()

if __name__ == "__main__":
    main()
