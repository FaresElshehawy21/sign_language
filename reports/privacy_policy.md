# Privacy-aware data handling policy

Scope: Sign Language Recognition prototype (24 static ASL letters). Course project, not a product.

## What is processed
- Camera or uploaded images: decoded in memory to get a prediction, then discarded. Never written to disk.

## What is stored
| Data | Where | What it contains | Consent |
|---|---|---|---|
| Prediction log | data/monitoring/predictions.jsonl | time (minute), model name, status, letters, confidence, hand label, timings | none needed: no image, landmarks, ID, IP |
| Feedback | data/feedback/feedback.jsonl | time (minute), model name, shown letter, correct yes/no, actual letter | explicit tick box, every time |
| Recordings (test data) | data/consented_recordings/ | participant code, landmark numbers, letter labels; hand-only crops only if the optional box is ticked | signed form (data/consent_form.md) |

## What is never stored
Full video, camera frames, faces, names, session IDs, IP addresses, free text.

## Rules
- Recording starts only with a signed form and the `--consent-signed` flag.
- A participant can ask for deletion at any time; their file is deleted by participant code.
- Stored hand crops are checked by a person after recording; any showing a face are deleted.
- Data is used only for this project. It is not shared outside the team and the instructors.
- Data folders are git-ignored; do not upload them to a public repository.
- Feedback is not used for training. New training data comes only from consented recordings after the
  signer-diversity check (mlops/retraining_plan.md).
- Server console output (access logs show client addresses) must not be saved or shared.

## Limits of this policy
Handled by one student team on a personal computer: no encryption at rest, no audit log, no formal retention schedule.
Suggested retention: delete monitoring and feedback logs at the end of the course.