"""Pick the 'uncertain' confidence threshold from VALIDATION tables only (never test data).
RULE (fixed before looking at these tables): lowest threshold in {0.5,0.7,0.8,0.9,0.95,0.99}
whose accuracy_on_kept on validation is >= 0.99; if none reaches it, use 0.99 and flag it.
Run evaluate.py for both selected runs first."""
import json
from src import config as C

SELECTED = {"landmark_mlp": "mlp_h512-256_d0.3_lr0.0003",
            "cnn_advanced": "cnnadv_d0.5_lr0.0003_t20"}
CANDIDATES = [0.5, 0.7, 0.8, 0.9, 0.95, 0.99]
TARGET = 0.99


def main():
    cfg = {}
    for kind, run in SELECTED.items():
        table = json.loads((C.ROOT / "reports" / "eval" / run / "threshold_table.json").read_text())
        rows = {r["threshold"]: r for r in table}
        chosen, flag = None, False
        for t in CANDIDATES:
            acc = rows[t]["accuracy_on_kept"]
            if acc is not None and acc >= TARGET:
                chosen = t
                break
        if chosen is None:
            chosen, flag = 0.99, True
        cfg[kind] = {"run": run, "threshold": chosen, "target_not_reached": flag,
                     "validation_row": rows[chosen]}
    path = C.ROOT / "reports" / "final_config.json"
    path.write_text(json.dumps(cfg, indent=2))
    print(json.dumps(cfg, indent=2))


if __name__ == "__main__":
    main()