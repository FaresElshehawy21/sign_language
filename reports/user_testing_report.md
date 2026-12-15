# User testing report (draft)

## Purpose
Check how the deployed prototype behaves across signers, backgrounds, lighting, distance, speed and
hand. The system recognizes only 24 static ASL letters. It is not a sign-language translator.

## Setup
- System: landmark MLP <run_name from /health>, confidence threshold 0.9, stabilizer: >=5 of the last 7 frames.
- Nothing was changed during testing. Computer / camera: <fill in>.
- Participants: <number> people (codes P00, P01, ...). <describe: students, signing experience: fill in>.
- Consent: <how it was obtained>. Only a participant code and the page's result were recorded. <Screenshots/video: yes/no, faces: yes/no>.

## Protocol
Letters: A, C, L, W, M, N, R, U. Conditions (fixed in advance): baseline, cluttered, dim, backlit, near,
far, fast, other_hand. One trial = hold the letter for 3 seconds, record what the page shows
(a letter, HOLD, NOT_SURE or NO_HAND).

## Results
<paste the tables from reports/user_test_summary.txt>

## Observations
<flicker? delay before a letter appears? which conditions failed? which letters were confused?>

## Limitations
- Few participants, one try per letter, informal setting: these are observations, not accuracy estimates.
- The model was never trained on mirrored hands: <numbers from the other_hand condition>.
- Detection of the hand by MediaPipe failed in about <x>% of attempts: <fill in from recordings or notes>.

## Changes made after testing
None. (If you change anything later, write it here and say it was after the tests.)