"""Summarize reports/user_test_log.csv by condition, signer and letter.
Outcomes: correct, wrong (another letter confirmed), not_confirmed (HOLD / NOT_SURE), no_hand."""
import pandas as pd
from src import config as C

LOG = C.ROOT / "reports" / "user_test_log.csv"
TOKENS = {"HOLD", "NOT_SURE", "NO_HAND"}
ORDER = ["correct", "wrong", "not_confirmed", "no_hand"]


def outcome(true, shown):
    if shown == true:
        return "correct"
    if shown == "NO_HAND":
        return "no_hand"
    if shown in ("HOLD", "NOT_SURE"):
        return "not_confirmed"
    return "wrong"


def table(df, by):
    t = pd.crosstab(df[by], df["outcome"]).reindex(columns=ORDER, fill_value=0)
    t["trials"] = t.sum(axis=1)
    t["correct_rate"] = (t["correct"] / t["trials"]).round(3)
    return t


def main():
    df = pd.read_csv(LOG, dtype=str).fillna("")
    for col in ("signer", "condition", "true_letter", "shown"):
        df[col] = df[col].str.strip()
    df["true_letter"] = df["true_letter"].str.upper()
    df["shown"] = df["shown"].str.upper()
    for i, r in df.iterrows():
        if r.true_letter not in C.LETTERS:
            raise SystemExit(f"Row {i + 2}: true_letter '{r.true_letter}' is not one of the 24 letters.")
        if r.shown not in C.LETTERS and r.shown not in TOKENS:
            raise SystemExit(f"Row {i + 2}: shown '{r.shown}' must be a letter, HOLD, NOT_SURE or NO_HAND.")
    df["outcome"] = [outcome(a, b) for a, b in zip(df.true_letter, df.shown)]

    parts = [f"Trials: {len(df)}, people: {df.signer.nunique()}", ""]
    for by in ("condition", "signer", "true_letter"):
        parts += [f"By {by}:", table(df, by).to_string(), ""]
    wrong = df[df.outcome == "wrong"].groupby(["true_letter", "shown"]).size().sort_values(ascending=False)
    parts += ["Wrong answers (true letter, shown, count):", wrong.to_string() if len(wrong) else "none", ""]
    text = "\n".join(parts)
    (C.ROOT / "reports" / "user_test_summary.txt").write_text(text)
    df.to_csv(C.ROOT / "reports" / "user_test_outcomes.csv", index=False)
    print(text)


if __name__ == "__main__":
    main()