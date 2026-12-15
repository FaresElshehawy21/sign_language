# Retraining plan

## Scope
Model: landmark MLP for 24 static ASL letters. Not a translator.

## When to consider retraining (triggers, not automatic)
1. Monitoring alerts (`/monitoring`) stay on for several days of REAL use: low confident share,
   many no-hand requests, slow responses, a single letter dominating. The limits are the author's
   starting values and are not validated (see mlops/monitor.py).
2. Feedback (self-selected, letters only) repeatedly reports the same wrong pair.
3. A signer-independent evaluation on new consented recordings falls clearly below the earlier one.
4. A new group of users or conditions is added (for example left-handed signers).

An alert alone is a reason to LOOK, not to retrain: in our own test session both alerts fired
because of empty frames and unusual conditions.

## Where new training data may come from
- Only NEW consented recordings (signed form, participant codes, landmarks only; hand-only crops only
  if the optional box is ticked). Never from feedback, which stores letters only.
- Never from monitoring logs (they contain no landmarks or images).

## Signer-diversity check (must pass BEFORE training)
Run: `python -m mlops.diversity_check`
- At least 5 new people, with at least 2 whose recordings were not used in an earlier test.
- No person supplies more than 30% of the new samples.
- Every one of the 24 letters has at least 50 samples from at least 3 people.
If it fails: record more people. Do not train.

## Rules that stay fixed
- A test set is never used for tuning, scaling or model selection. Recordings used to evaluate a model
  are kept apart from those used to train it.
- The same shared preprocessing module is used in training and inference.
- No horizontal flip as augmentation unless it has been tested on the recordings first.
- Selection rule is written down before the new results are seen (as in Stage 2).

## Steps
1. Record new people with consent. 2. Diversity check. 3. Train with the same recipe, log the run in MLflow.
4. Evaluate on a held-out recording set of different people. 5. Compare with the production model on that
same set. 6. Promote only if better in a way larger than the noise; record the decision with
`python -m mlops.mlflow_setup`. 7. Keep the old model for rollback.

## Not available
No automatic retraining. A person decides and records why.