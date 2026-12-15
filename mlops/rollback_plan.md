# Rollback plan

## What can go wrong
After a new model is deployed: much lower confident share, wrong letters reported in feedback,
failed signer-independent evaluation, or a crash on start-up.

## What is kept
- Every trained model stays in `models/` (never deleted).
- `reports/versions/` holds a record per registered version (file, SHA-256, threshold, metrics).
- The MLflow registry (`mlflow.db`) keeps all versions; the alias `production` marks the deployed one.
- `reports/final_config.json` decides what the service loads; a backup is saved before every switch.

## Steps
1. `python -m mlops.rollback --list`  (shows the current model and registered versions)
2. `python -m mlops.rollback --to <previous_run_name>`
3. Restart the service: `uvicorn api.main:app --port 8000`
4. Check `/health`: `run_name` and `threshold` match the old model.
5. Run `python -m pytest`; try one image with `/predict`.
6. In MLflow, move the alias `production` back to the old version, and write the reason in the record.
7. Note the date, the reason and who decided in a short text file next to the version records.

## Limits
- The threshold in `final_config.json` was chosen for one model on validation data; after a rollback
  to a different model, check that it still fits.
- Rolling back does not remove monitoring or feedback data already stored.