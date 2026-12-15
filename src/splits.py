"""Creates the splits and writes the class dictionary + vocabulary list.

SPLIT LOGIC (document this in the report):
- Signer IDs do not exist in Sign Language MNIST, so a signer split is impossible.
- train CSV (exact duplicates removed) -> train 85% / val 15%, stratified. Val is for tuning ONLY.
- test CSV -> "benchmark test". Do NOT use it for tuning, scaling, or model selection.
  It is NOT signer-independent.
- Consented recordings of NEW people -> final signer-independent test (record_consented.py).
"""
import json
import numpy as np
from src import config as C
from src.data import load_csv, make_train_val


def main():
    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    X, y = load_csv("sign_mnist_train.csv")
    X_tr, X_val, y_tr, y_val = make_train_val(X, y)
    X_te, y_te = load_csv("sign_mnist_test.csv")

    np.savez_compressed(C.PROCESSED_DIR / "train.npz", X=X_tr, y=y_tr)
    np.savez_compressed(C.PROCESSED_DIR / "val.npz", X=X_val, y=y_val)
    np.savez_compressed(C.PROCESSED_DIR / "benchmark_test.npz", X=X_te, y=y_te)

    (C.ROOT / "data" / "class_dictionary.json").write_text(
        json.dumps({"index_to_letter": C.INDEX_TO_LETTER, "scope": C.SCOPE_STATEMENT}, indent=2))

    desc = {
        "train": int(len(y_tr)), "val": int(len(y_val)), "benchmark_test": int(len(y_te)),
        "signer_split": False,
        "reason": "Sign Language MNIST has no signer IDs",
        "signer_independent_test": "consented recordings of new people (to be collected)",
    }
    (C.FIG_DIR.parent / "split_description.json").write_text(json.dumps(desc, indent=2))

    vocab = ["# Supported vocabulary", "", C.SCOPE_STATEMENT, "",
             "| Index | Letter |", "|---|---|"]
    vocab += [f"| {i} | {c} |" for i, c in enumerate(C.LETTERS)]
    vocab += ["", "Not supported: J and Z (need motion), digits, words, sentences, other sign languages."]
    (C.FIG_DIR.parent / "vocabulary.md").write_text("\n".join(vocab), encoding="utf-8")
    print(json.dumps(desc, indent=2))


if __name__ == "__main__":
    main()