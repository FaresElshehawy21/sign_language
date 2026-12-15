"""Stabilizer: majority vote over the last N frames to stop flicker.
Input per frame: a letter, or None (no hand / uncertain). None never gets a vote.
A letter is confirmed only if it has at least min_votes of the last `window` frames.
min_votes must be a strict majority of window, so two letters can never both qualify."""
from collections import Counter, deque


class Stabilizer:
    def __init__(self, window: int = 7, min_votes: int = 5):
        if not (1 <= min_votes <= window) or min_votes * 2 <= window:
            raise ValueError("min_votes must be a strict majority of window (and <= window)")
        self.window, self.min_votes = window, min_votes
        self.history = deque(maxlen=window)

    def update(self, sign):
        """Returns (stable_letter or None, votes for the leading letter)."""
        self.history.append(sign)
        counts = Counter(s for s in self.history if s is not None)
        if not counts:
            return None, 0
        letter, votes = counts.most_common(1)[0]
        return (letter if votes >= self.min_votes else None), votes

    def reset(self):
        self.history.clear()