"""
RouterBench - Dataset Statistics for `routerbench_raw.pkl`

Reports, in nine numbered steps:
  1. Imports
  2. Download the raw pickle from Hugging Face (cached after first run)
  3. Load the pickle and inspect schema
  4. Distinct queries
  5. Distinct dataset labels (fine-grained + top-level families)
  6. Distinct models + verify the complete (query x model) grid
  7. Performance score statistics (per-inference and per-model)
  8. Cost statistics (per-inference and per-model)
  9. One-glance summary dict

References used for the additional attributes in steps 7-8:
  [1] Hu, Q.J. et al. "RouterBench: A Benchmark for Multi-LLM Routing System."
      arXiv:2403.12031, 2024.
  [4] Hugging Face dataset card for `withmartian/routerbench`.

Run:
    python routerbench_stats.py
    python routerbench_stats.py --no-plot     # skip matplotlib figure
    python routerbench_stats.py --pkl PATH    # use an existing pickle file
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Step 2 - Download
# ---------------------------------------------------------------------------
def download_pickle(data_dir: Path) -> Path:
    """Download routerbench_raw.pkl from Hugging Face (cached after first run)."""
    from huggingface_hub import hf_hub_download

    data_dir.mkdir(exist_ok=True)
    path = hf_hub_download(
        repo_id="withmartian/routerbench",
        filename="routerbench_raw.pkl",
        repo_type="dataset",
        local_dir=str(data_dir),
    )
    return Path(path)


# ---------------------------------------------------------------------------
# Step 5 helper - map fine-grained eval_name -> top-level benchmark family
# ---------------------------------------------------------------------------
def to_family(eval_name: str) -> str:
    name = eval_name.lower()
    if name.startswith("mmlu"):
        return "MMLU"
    if name.startswith("hellaswag"):
        return "HellaSwag"
    if name.startswith("grade-school-math") or "gsm" in name:
        return "GSM8K"
    if name.startswith("arc"):
        return "ARC-Challenge"
    if name.startswith("winogrande"):
        return "Winogrande"
    if name.startswith("mbpp"):
        return "MBPP"
    if name.startswith("mtbench"):
        return "MT-Bench"
    return "RAG"


def banner(title: str) -> None:
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pkl",
        type=Path,
        default=None,
        help="Path to an existing routerbench_raw.pkl (skips download).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Directory used to cache the downloaded pickle (default: ./data).",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip the cost-vs-quality matplotlib scatter plot.",
    )
    args = parser.parse_args()

    pd.set_option("display.max_colwidth", 80)
    pd.set_option("display.width", 160)

    # -----------------------------------------------------------------------
    # Step 2 - Download (or reuse an existing pickle)
    # -----------------------------------------------------------------------
    banner("Step 2 - Fetch the raw pickle")
    if args.pkl is not None:
        pkl_path = args.pkl
        if not pkl_path.exists():
            raise SystemExit(f"--pkl path does not exist: {pkl_path}")
    else:
        pkl_path = download_pickle(args.data_dir)
    print(f"File on disk: {pkl_path}")
    print(f"Size (MB)   : {pkl_path.stat().st_size / 1024**2:.1f}")

    # -----------------------------------------------------------------------
    # Step 3 - Load and inspect schema
    # -----------------------------------------------------------------------
    banner("Step 3 - Load the pickle and inspect schema")
    df = pd.read_pickle(pkl_path)
    print(f"Type : {type(df).__name__}")
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print("\nDtypes:")
    print(df.dtypes)
    print("\nFirst 2 rows:")
    print(df.head(2))

    # -----------------------------------------------------------------------
    # Step 4 - Distinct queries
    # -----------------------------------------------------------------------
    banner("Step 4 - Number of distinct queries")
    n_rows = len(df)
    n_sample_ids = df["sample_id"].nunique()
    n_prompts = df["prompt"].astype(str).nunique()
    print(f"Total rows (inferences) : {n_rows:,}")
    print(f"Distinct sample_id      : {n_sample_ids:,}")
    print(f"Distinct prompts        : {n_prompts:,}")
    assert n_sample_ids == n_prompts, (
        "sample_id and prompt should agree on the unique-query count"
    )
    print(f"\n=> Number of distinct queries = {n_sample_ids:,}")

    # -----------------------------------------------------------------------
    # Step 5 - Distinct dataset labels (fine-grained + family rollup)
    # -----------------------------------------------------------------------
    banner("Step 5 - Number of distinct dataset labels")
    eval_labels = sorted(df["eval_name"].unique())
    print(f"Distinct fine-grained labels (`eval_name`): {len(eval_labels)}")
    print(f"First 10 labels: {eval_labels[:10]}")

    df["family"] = df["eval_name"].map(to_family)
    family_summary = (
        df.groupby("family")
        .agg(
            n_subtasks=("eval_name", "nunique"),
            n_queries=("sample_id", "nunique"),
            n_inferences=("sample_id", "size"),
        )
        .sort_values("n_queries", ascending=False)
    )
    print(f"\nDistinct top-level benchmark families: {df['family'].nunique()}")
    print(family_summary)

    # -----------------------------------------------------------------------
    # Step 6 - Distinct models + complete-grid check
    # -----------------------------------------------------------------------
    banner("Step 6 - Number of distinct models")
    model_counts = df["model_name"].value_counts()
    print(f"Distinct models: {model_counts.size}\n")
    print(model_counts.to_frame("n_inferences"))

    expected = n_sample_ids * model_counts.size
    print(
        f"\nUnique queries x #models = {n_sample_ids:,} x {model_counts.size} "
        f"= {expected:,}"
    )
    print(f"Actual rows in pickle    = {n_rows:,}")
    print(f"Grid is complete?        {expected == n_rows}")

    # -----------------------------------------------------------------------
    # Step 7 - Performance score statistics
    # -----------------------------------------------------------------------
    banner("Step 7 - Performance score statistics (ref [1] / [4])")
    perf = df["performance"].astype(float)
    print(f"Distinct performance values: {sorted(perf.unique())}")
    print(f"Global mean performance    : {perf.mean():.4f}")
    print(f"Min / Max                  : {perf.min()} / {perf.max()}")

    per_model_perf = (
        df.assign(performance=perf)
        .groupby("model_name")["performance"]
        .mean()
        .sort_values(ascending=False)
    )
    print("\nPer-model average performance:")
    print(per_model_perf.to_frame("avg_performance"))

    # -----------------------------------------------------------------------
    # Step 8 - Cost statistics
    # -----------------------------------------------------------------------
    banner("Step 8 - Cost statistics (USD per inference) (ref [1] / [4])")
    print("Global cost statistics:")
    print(df["cost"].describe().to_frame("USD"))

    per_model = (
        df.assign(performance=perf)
        .groupby("model_name")
        .agg(
            avg_performance=("performance", "mean"),
            avg_cost_usd=("cost", "mean"),
            total_cost_usd=("cost", "sum"),
            n_inferences=("cost", "size"),
        )
        .sort_values("avg_performance", ascending=False)
    )
    print("\nPer-model cost + performance:")
    print(per_model)

    if not args.no_plot:
        try:
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(8, 5))
            ax.scatter(per_model["avg_cost_usd"], per_model["avg_performance"], s=60)
            for name, row in per_model.iterrows():
                ax.annotate(
                    name,
                    (row["avg_cost_usd"], row["avg_performance"]),
                    xytext=(5, 3),
                    textcoords="offset points",
                    fontsize=8,
                )
            ax.set_xscale("log")
            ax.set_xlabel("Average cost per inference (USD, log scale)")
            ax.set_ylabel("Average performance (0-1)")
            ax.set_title("RouterBench: per-model cost vs. quality")
            ax.grid(True, which="both", linestyle=":", alpha=0.5)
            plt.tight_layout()
            out_png = Path("cost_vs_quality.png")
            fig.savefig(out_png, dpi=150)
            print(f"\nSaved scatter plot -> {out_png.resolve()}")
            plt.close(fig)
        except ImportError:
            print("\n(matplotlib not installed; skipping scatter plot)")

    # -----------------------------------------------------------------------
    # Step 9 - Summary dict
    # -----------------------------------------------------------------------
    banner("Step 9 - One-glance summary")
    summary = {
        "total_inferences": n_rows,
        "distinct_queries": int(n_sample_ids),
        "distinct_eval_names": int(df["eval_name"].nunique()),
        "distinct_benchmark_families": int(df["family"].nunique()),
        "distinct_models": int(model_counts.size),
        "grid_is_complete": bool(n_rows == n_sample_ids * model_counts.size),
        "performance_min": float(perf.min()),
        "performance_max": float(perf.max()),
        "performance_global_mean": round(float(perf.mean()), 4),
        "cost_usd_min": float(df["cost"].min()),
        "cost_usd_max": float(df["cost"].max()),
        "cost_usd_mean": round(float(df["cost"].mean()), 6),
        "cost_usd_total_corpus": round(float(df["cost"].sum()), 2),
    }
    for k, v in summary.items():
        print(f"{k:<30s} {v}")


if __name__ == "__main__":
    main()
