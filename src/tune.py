"""Small fixed-grid tuning. Selection rule fixed in advance: highest VAL macro F1 per family.
Test sets are never opened (train.py never loads them).
Usage: python -m src.tune --which mlp     (12 runs)
       python -m src.tune --which cnn     (4 runs, grouped_t20 split)"""
import argparse
import itertools
import subprocess
import sys


def run(args):
    print(">>", " ".join(args), flush=True)
    if subprocess.run([sys.executable, "-m", "src.train", *args]).returncode != 0:
        print("FAILED:", args, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", required=True, choices=["mlp", "cnn"])
    a = ap.parse_args()
    if a.which == "mlp":
        for hidden, drop, lr in itertools.product(["128,64", "256,128", "512,256"], [0.3, 0.5], [1e-3, 3e-4]):
            name = f"mlp_h{hidden.replace(',', '-')}_d{drop}_lr{lr}"
            run(["--model", "landmark_mlp", "--epochs", "100", "--hidden", hidden,
                 "--dropout", str(drop), "--lr", str(lr), "--run-name", name])
    else:
        for drop, lr in itertools.product([0.3, 0.5], [1e-3, 3e-4]):
            name = f"cnnadv_d{drop}_lr{lr}_t20"
            run(["--model", "cnn_advanced", "--epochs", "60", "--split-version", "grouped_t20",
                 "--dropout", str(drop), "--lr", str(lr), "--run-name", name])


if __name__ == "__main__":
    main()