"""Per-seed McNemar test: Strat II (deterministic) vs LC across all datasets."""

from pathlib import Path
import pandas as pd
from scipy.stats import binomtest

DATASETS = {
    "imdb": ("imdb", 15),
    "ade_corpus": ("ade_corpus", 15),
    "amazon": ("amazon", 15),
    "agnews": ("agnews", 15),
    "tweet_eval": ("tweet_eval", 15),
    "civil_comments": ("civil_comments", 15),
}

DATASET_LABELS = {
    "imdb": "IMDB",
    "ade_corpus": "ADE Corpus",
    "amazon": "Amazon",
    "agnews": "AG News",
    "tweet_eval": "Tweet Eval",
    "civil_comments": "Civil Comm.",
}


def per_seed_mcnemar(runs_dir: Path):
    rows = []
    for ds_key, (ds_prefix, max_seeds) in DATASETS.items():
        for seed in range(1, max_seeds + 1):
            run_name = f"{ds_prefix}_{seed}_static"
            from utils import load_predictions
            run_dir = runs_dir / run_name
            try:
                df_det = load_predictions(run_dir, "deterministic")
                df_lc = load_predictions(run_dir, "lc")
            except Exception:
                continue

            y_true = df_det["label"].values
            preds_det = df_det["pred"].values
            preds_lc = df_lc["pred"].values

            det_correct = (preds_det == y_true)
            lc_correct = (preds_lc == y_true)

            # n_10: det correct, lc wrong (det wins)
            n_10 = int((det_correct & ~lc_correct).sum())
            # n_01: det wrong, lc correct (lc wins)
            n_01 = int((~det_correct & lc_correct).sum())

            total_disc = n_10 + n_01
            if total_disc == 0:
                p_val = 1.0
            else:
                result = binomtest(n_10, total_disc, 0.5)
                p_val = result.pvalue

            winner = "Det" if n_10 > n_01 else ("LC" if n_01 > n_10 else "Tie")

            rows.append({
                "dataset": ds_key,
                "dataset_label": DATASET_LABELS[ds_key],
                "seed": seed,
                "det_wins": n_10,
                "lc_wins": n_01,
                "discordant": total_disc,
                "p_value": p_val,
                "significant_05": p_val < 0.05,
                "winner": winner,
            })

    df = pd.DataFrame(rows)

    # Print per-dataset summary
    print("=" * 80)
    print("PER-SEED McNEMAR: Strat II (Deterministic) vs LC")
    print("=" * 80)

    summary_rows = []
    for ds_key in DATASETS:
        subset = df[df["dataset"] == ds_key]
        if len(subset) == 0:
            continue
        label = DATASET_LABELS[ds_key]
        n_seeds = len(subset)
        det_seed_wins = (subset["winner"] == "Det").sum()
        lc_seed_wins = (subset["winner"] == "LC").sum()
        ties = (subset["winner"] == "Tie").sum()
        n_sig = subset["significant_05"].sum()
        n_sig_det = ((subset["significant_05"]) & (subset["winner"] == "Det")).sum()
        n_sig_lc = ((subset["significant_05"]) & (subset["winner"] == "LC")).sum()

        # Aggregated McNemar across seeds
        total_det_wins = subset["det_wins"].sum()
        total_lc_wins = subset["lc_wins"].sum()
        total_disc = total_det_wins + total_lc_wins
        if total_disc > 0:
            agg_result = binomtest(total_det_wins, total_disc, 0.5)
            agg_p = agg_result.pvalue
        else:
            agg_p = 1.0

        print(f"\n{label} (N={n_seeds} seeds):")
        print(f"  Seeds where Det wins: {det_seed_wins}/{n_seeds}")
        print(f"  Seeds where LC wins:  {lc_seed_wins}/{n_seeds}")
        print(f"  Ties: {ties}")
        print(f"  Seeds significant (p<0.05): {n_sig} ({n_sig_det} Det, {n_sig_lc} LC)")
        print(f"  Aggregated: Det {total_det_wins} vs LC {total_lc_wins}, p={agg_p:.2e}")

        # Per-seed details
        for _, row in subset.iterrows():
            sig = "*" if row["significant_05"] else ""
            print(f"    Seed {row['seed']:2d}: Det {row['det_wins']:5d} vs LC {row['lc_wins']:5d}  "
                  f"p={row['p_value']:.4f} {row['winner']}{sig}")

        summary_rows.append({
            "Dataset": label,
            "N": n_seeds,
            "Det wins": int(det_seed_wins),
            "LC wins": int(lc_seed_wins),
            "Ties": int(ties),
            "Sig. (p<0.05)": f"{n_sig_det}D/{n_sig_lc}L",
            "Agg. p": f"{agg_p:.1e}",
        })

    # Print LaTeX table
    print("\n\n=== LaTeX Table ===\n")
    print(r"\begin{table}[!htbp]")
    print(r"\centering\small")
    print(r"\caption{\textbf{Per-Seed McNemar Analysis: Strat~II vs.\ LC.} For each seed, we compute McNemar's exact test on the per-seed test set. ``Det/LC wins'' counts seeds where each method has more correct predictions. ``Sig.'' counts seeds reaching $p < 0.05$ (D = Det wins, L = LC wins). ``Agg.\ $p$'' is the aggregated McNemar $p$-value across all seeds.}")
    print(r"\label{tab:per_seed_mcnemar}")
    print(r"\begin{tabular}{@{}lcccccc@{}}")
    print(r"\toprule")
    print(r"\textbf{Dataset} & $N$ & \textbf{Det wins} & \textbf{LC wins} & \textbf{Ties} & \textbf{Sig.} & \textbf{Agg.\ $p$} \\ \midrule")
    for row in summary_rows:
        print(f"\\textbf{{{row['Dataset']}}} & {row['N']} & {row['Det wins']} & {row['LC wins']} & {row['Ties']} & {row['Sig. (p<0.05)']} & ${row['Agg. p']}$ \\\\")
    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\end{table}")

    # Save CSV
    out_path = Path(__file__).parent.parent / "figures" / "per_seed_mcnemar.csv"
    df.to_csv(out_path, index=False)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    runs_dir = Path(__file__).parent.parent.parent / "runs"
    per_seed_mcnemar(runs_dir)
