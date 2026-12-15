"""Record the signer-independent TEST set from NEW people, ONLY with a signed consent form.

CONSENT RULES enforced here:
- You must pass --consent-signed (confirms the paper form data/consent_form.md is signed).
- Only a participant CODE (P01, P02...) is stored, never a name.
- By default ONLY normalized landmark numbers are saved. No images, no video.
- With --save-images (only if the participant ticked the optional box) the script saves a
  square crop around the HAND only, never the full camera frame.
- Output goes to data/consented_recordings/ (git-ignored).
These people must NEVER be used for training or tuning. They are the final test only.

Usage:
  python -m src.record_consented --participant P01 --consent-signed
  python -m src.record_consented --participant P01 --consent-signed --save-images
Keys: SPACE = capture the shown letter, S = skip letter, Q = quit and save.
Keep your hand below your chin and away from your face. After recording, open the crop images
and DELETE any that show a face.
"""
import argparse
import json
import time
import cv2
import numpy as np
from src import config as C
from src.landmarks import LandmarkExtractor

OUT = C.ROOT / "data" / "consented_recordings"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--participant", required=True, help="code like P01, not a real name")
    ap.add_argument("--consent-signed", action="store_true")
    ap.add_argument("--save-images", action="store_true", help="save hand-only crops (optional consent)")
    ap.add_argument("--frames", type=int, default=15, help="frames kept per letter")
    a = ap.parse_args()
    if not a.consent_signed:
        raise SystemExit("Stop: get the consent form signed first, then add --consent-signed.")

    OUT.mkdir(parents=True, exist_ok=True)
    ext = LandmarkExtractor()
    cap = cv2.VideoCapture(0)
    feats, labels, hands, files = [], [], [], []
    stats = {}   # per letter: frames tried vs frames with a hand found
    quit_all = False

    for letter in C.LETTERS:
        if quit_all:
            break
        while True:
            ok, frame = cap.read()
            if not ok:
                raise SystemExit("Camera not available.")
            view = frame.copy()
            cv2.putText(view, f"Show: {letter}   SPACE=capture  S=skip  Q=quit",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow("Recording (landmarks only by default)", view)
            k = cv2.waitKey(30) & 0xFF
            if k == ord("q"):
                quit_all = True
                break
            if k == ord("s"):
                break
            if k == ord(" "):
                got, tries = 0, 0
                while got < a.frames and tries < a.frames * 6:
                    tries += 1
                    ok, frame = cap.read()
                    if not ok:
                        break
                    out = ext.extract_with_box(frame)      # same shared normalization as training
                    if out is None:
                        continue
                    f, side, (x0, y0, x1, y1) = out
                    fname = ""
                    if a.save_images:
                        crop = frame[y0:y1, x0:x1]         # hand-only crop, NEVER the full frame
                        if crop.size == 0:
                            continue
                        fname = f"{a.participant}_{letter}_{got:02d}.jpg"
                        cv2.imwrite(str(OUT / fname), crop)
                    feats.append(f); labels.append(C.LETTER_TO_INDEX[letter])
                    hands.append(side); files.append(fname)
                    got += 1
                    time.sleep(0.05)
                stats[letter] = {"attempts": tries, "hand_found": got}
                print(f"{letter}: kept {got} frames")
                break

    cap.release()
    cv2.destroyAllWindows()
    if feats:
        np.savez_compressed(OUT / f"{a.participant}_landmarks.npz",
                            X=np.array(feats, dtype=np.float32),
                            y=np.array(labels, dtype=np.int64), hand=np.array(hands),
                            file=np.array(files), stats_json=np.array(json.dumps(stats)))
        print(f"Saved {len(feats)} samples for {a.participant}")


if __name__ == "__main__":
    main()