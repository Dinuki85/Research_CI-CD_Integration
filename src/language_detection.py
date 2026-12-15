import os
import sys
import joblib
from pathlib import Path
from scipy.sparse import hstack, csr_matrix

import os
import sys
from pathlib import Path
from typing import Any, Iterable, List, Set, Tuple, Union

import joblib
from scipy.sparse import csr_matrix, hstack

MODEL_PATH: Path = Path("models/best_language_classifier.joblib")
VALID_EXTENSIONS: Set[str] = {".py", ".java", ".cs", ".js", ".php"}
PYTHON_ONLY_OUTPUT: str = "python_files.txt"


def load_model(model_path: Path) -> Tuple[Any, Any, Any, List[str]]:
    """Load the language classifier bundle.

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


def is_valid_source(file_path: Path) -> bool:
    """Determine whether a file should be processed.

    Skips hidden directories, any path containing a "models" component,
    and files whose extensions are not in ``VALID_EXTENSIONS``.

    Args:
        file_path: Path to the file being examined.

    Returns:
        True if the file is a candidate for language detection.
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
    model: Any,
    tfidf_char: Any,
    tfidf_word: Any,
    class_names: List[str],
) -> str:
    """Predict the programming language of a file's content.

    Args:
        file_path: Path to the file (used for filename features).
        content: Full text content of the file.
        model: Trained classifier.
        tfidf_char: Character‑level TF‑IDF transformer.
        tfidf_word: Word‑level TF‑IDF transformer.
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

    pred_label = model.predict(features)[0]
    return class_names[pred_label]


def write_python_file_list(python_files: List[str], output_path: str = PYTHON_ONLY_OUTPUT) -> None:
    """Write the list of detected Python files to a text file.

    Args:
        python_files: List of file paths as strings.
        output_path: Destination file path.
    """
    with open(output_path, "w", encoding="utf-8") as fp:
        for path in python_files:
            fp.write(f"{path}\n")


def update_github_output(github_output: Union[str, None], **kv_pairs: str) -> None:
    """Append key‑value pairs to the GitHub Actions output file.

    Args:
        github_output: Path to the GITHUB_OUTPUT file, or None.
        **kv_pairs: Arbitrary keyword arguments to write as ``key=value`` lines.
    """
    if not github_output:
        return
    with open(github_output, "a", encoding="utf-8") as f:
        for key, value in kv_pairs.items():
            f.write(f"{key}={value}\n")


def main() -> None:
    """Detect programming languages in the repository and decide pipeline flow.

    The function loads a pre‑trained classifier, scans source files, and
    determines whether to proceed with Python‑only processing, halt due to
    unsupported languages, or continue with mixed content.
    """
    try:
        model, tfidf_char, tfidf_word, class_names = load_model(MODEL_PATH)
    except FileNotFoundError as exc:
        print(exc)
        sys.exit(1)

    print("Scanning files for language detection...")

    python_detected = False
    other_language_detected = False
    detected_other_languages: Set[str] = set()
    python_files: List[str] = []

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
                python_files.append(str(file_path))
            else:
                other_language_detected = True
                detected_other_languages.add(str(prediction))
                print(f"Detected other language ({prediction}) in file: {file_path}")
        except Exception as e:
            print(f"Error processing {file_path}: {e}")

    github_output = os.environ.get("GITHUB_OUTPUT")
    langs = ", ".join(detected_other_languages)

    if other_language_detected and python_detected:
        print(f"Mixed repo detected. Non-Python languages found: {langs}")
        print(f"Proceeding with {len(python_files)} Python file(s) only. Skipping: {langs}")
        write_python_file_list(python_files)
        update_github_output(
            github_output,
            proceed="true",
            python_only_mode="true",
            skipped_languages=langs,
        )
        return

    if other_language_detected and not python_detected:
        print(f"Non-Python language detected ({langs}). No Python files found. Stopping system.")
        update_github_output(github_output, proceed="false", detected_languages=langs)
        sys.exit(1)

    if python_detected:
        print("Only Python files detected. Proceeding...")
        update_github_output(github_output, proceed="true")
        return

    print("No readable source files found.")
    update_github_output(github_output, proceed="false")


if __name__ == "__main__":
    main()

if __name__ == "__main__":
    main()
