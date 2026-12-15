"""Table of all runs, from the saved JSON files. Leaky runs are flagged so nobody quotes them."""
import json
import pandas as pd
from src import config as C

rows = []
for p in sorted((C.ROOT / "reports" / "runs").glob("*.json")):
    d = json.loads(p.read_text())
    split = d.get("split_version", "-")
    leaky = d["model"] != "landmark_mlp" and split in ("-", "random", "grouped")
    rows.append({"run": d["run_name"], "model": d["model"], "split": split,
                 "val_acc": d["val_accuracy"], "val_macro_f1": d["val_macro_f1"],
                 "epochs": d["epochs_run"], "note": "LEAKY SPLIT - do not quote" if leaky else ""})
df = pd.DataFrame(rows).sort_values(["model", "val_macro_f1"], ascending=[True, False])
df.to_csv(C.ROOT / "reports" / "all_runs_summary.csv", index=False)
print(df.to_string(index=False))