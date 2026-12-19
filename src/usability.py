"""Usability test analysis: SUS scores, task success and times (report 4.3, notebook §7).

Reads docs/usability/results.csv (one row per participant, P1-P5), written from
the session sheets. Protocol: docs/usability/protocol.md.

Run from the repo root:
    python -m src.usability          # print the tables
    python -m src.usability --save   # also save the figures to images/
"""

import argparse
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_CSV = REPO_ROOT / "docs" / "usability" / "results.csv"

SUS_ITEMS = [f"sus{i}" for i in range(1, 11)]
TASKS = {
    "t1": "T1 Enter patient A",
    "t2": "T2 Read risk and band",
    "t3": "T3 Top two factors",
    "t4": "T4 Fix a wrong value",
    "t5": "T5 Effect of one change",
    "t6": "T6 Diagnostic use?",
}
RESULT_CODES = {"S": "Success", "H": "With help", "F": "Failure"}
SUS_AVERAGE = 68  # commonly used average SUS score (Sauro, 2011)


def load_results(path=RESULTS_CSV):
    """Read the results file and check its values."""
    df = pd.read_csv(path, dtype={"participant": str})
    check_results(df)
    return df.set_index("participant")


def check_results(df):
    """Raise ValueError if a SUS answer is not 1-5 or a task result is not S/H/F."""
    missing = [col for col in SUS_ITEMS + [f"{t}_result" for t in TASKS] if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    sus = df[SUS_ITEMS]
    if sus.isna().any().any() or not sus.isin([1, 2, 3, 4, 5]).all().all():
        raise ValueError("Every SUS answer must be a whole number from 1 to 5.")
    for task in TASKS:
        bad = ~df[f"{task}_result"].isin(list(RESULT_CODES))
        if bad.any():
            raise ValueError(f"{task}_result must be S, H or F (row {list(df.index[bad])}).")


def sus_score(answers):
    """SUS score (0-100) from the ten answers (1-5) in item order.

    Odd items: answer - 1. Even items: 5 - answer. Sum x 2.5 (Brooke, 1996).
    """
    answers = list(answers)
    if len(answers) != 10 or any(a not in (1, 2, 3, 4, 5) for a in answers):
        raise ValueError("SUS needs ten answers from 1 to 5.")
    total = sum(a - 1 if i % 2 == 0 else 5 - a for i, a in enumerate(answers))
    return total * 2.5


def sus_scores(df):
    """SUS score of every participant, as a Series."""
    return df[SUS_ITEMS].apply(lambda row: sus_score(row.astype(int)), axis=1).rename("sus")


def sus_summary(df):
    """Mean, median, min and max SUS over the participants."""
    scores = sus_scores(df)
    return {
        "n": int(scores.size),
        "mean": float(scores.mean()),
        "median": float(scores.median()),
        "min": float(scores.min()),
        "max": float(scores.max()),
    }


def task_table(df):
    """One row per task: how many participants succeeded, needed help or failed."""
    rows = {}
    for task, name in TASKS.items():
        counts = df[f"{task}_result"].value_counts()
        rows[name] = {label: int(counts.get(code, 0)) for code, label in RESULT_CODES.items()}
        time_col = f"{task}_time_s"
        if time_col in df.columns and df[time_col].notna().any():
            rows[name]["Median time (s)"] = float(df[time_col].median())
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "Task"
    return table


def plot_sus(df):
    """SUS score per participant with the average line."""
    import matplotlib.pyplot as plt

    from src.plot_style import COLORS, apply_style

    apply_style()
    scores = sus_scores(df)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.bar(scores.index, scores.values, color=COLORS["model"])
    ax.axhline(SUS_AVERAGE, color=COLORS["reference"], linestyle="--", linewidth=1)
    ax.text(len(scores) - 0.5, SUS_AVERAGE + 1.5, f"common average ({SUS_AVERAGE})", ha="right", fontsize=9)
    ax.axhline(scores.mean(), color=COLORS["comparison"], linewidth=1.5)
    ax.text(-0.4, scores.mean() + 1.5, f"our mean ({scores.mean():.0f})", fontsize=9, color=COLORS["comparison"])
    ax.set_ylim(0, 100)
    ax.set_ylabel("SUS score (0-100)")
    ax.set_xlabel("Participant")
    ax.set_title(f"System Usability Scale per participant (n = {len(scores)})")
    fig.tight_layout()
    return fig


def plot_tasks(df):
    """Stacked bars: for each task, how many participants succeeded, needed help or failed."""
    import matplotlib.pyplot as plt

    from src.plot_style import COLORS, apply_style

    apply_style()
    table = task_table(df)[list(RESULT_CODES.values())].iloc[::-1]
    colours = {"Success": COLORS["low"], "With help": COLORS["medium"], "Failure": COLORS["high"]}
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    left = pd.Series(0, index=table.index)
    for label in table.columns:
        ax.barh(table.index, table[label], left=left, color=colours[label], label=label)
        left += table[label]
    ax.set_xlim(0, len(df))
    ax.set_xlabel("Participants")
    ax.set_title(f"Task results (n = {len(df)})")
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.38))
    fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(description="SUS and task results of the usability test.")
    parser.add_argument("--save", action="store_true", help="save the figures to images/")
    parser.add_argument("--results", default=RESULTS_CSV, help="path to results.csv")
    args = parser.parse_args()

    df = load_results(args.results)
    if df.empty:
        print("No sessions in results.csv yet.")
        return
    print(sus_scores(df).to_string())
    print({k: round(v, 1) for k, v in sus_summary(df).items()})
    print(task_table(df).to_string())

    if args.save:
        from src.plot_style import save_figure

        for name, fig in {"usability_sus": plot_sus(df), "usability_tasks": plot_tasks(df)}.items():
            print(f"Saved {save_figure(fig, name)}")


if __name__ == "__main__":
    main()
