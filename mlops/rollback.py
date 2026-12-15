"""Rollback: choose which model version the service loads.

How it works: reports/final_config.json holds the deployed run name and threshold.
`python -m mlops.rollback --list`              shows saved version records
`python -m mlops.rollback --to <run_name>`      switches to that run (keeps a backup of the config)
The service must be restarted afterwards. The previous .keras file is never deleted.
Only the models/ files that exist can be rolled back to."""
import argparse
import json
import shutil
from datetime import datetime, timezone

from src import config as C

CONFIG = C.ROOT / "reports" / "final_config.json"
BACKUPS = C.ROOT / "reports" / "versions" / "config_backups"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--to", help="run name to switch to, e.g. mlp_h256-128_d0.3_lr0.0003")
    a = ap.parse_args()
    cfg = json.loads(CONFIG.read_text())
    cur = cfg["landmark_mlp"]["run"]
    if a.list or not a.to:
        print("Current:", cur)
        for p in sorted((C.ROOT / "reports" / "versions").glob("v*_*.json")):
            d = json.loads(p.read_text())
            print(f"  version {d['version']}: {d['training_run']}  (registered {d['registered_utc']})")
        return
    target = C.ROOT / "models" / f"{a.to}.keras"
    if not target.exists():
        raise SystemExit(f"{target} does not exist. Nothing changed.")
    BACKUPS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    shutil.copy(CONFIG, BACKUPS / f"final_config_{stamp}.json")
    cfg["landmark_mlp"]["run"] = a.to
    cfg["landmark_mlp"]["rolled_back_from"] = cur
    CONFIG.write_text(json.dumps(cfg, indent=2))
    print(f"Switched {cur} -> {a.to}. Restart the server (uvicorn) to load it.")
    print("NOTE: the threshold was chosen for the previous model; re-check it before relying on this.")


if __name__ == "__main__":
    main()