# RouterBench raw-pickle statistics

A step-by-step walkthrough of [`withmartian/routerbench`](https://huggingface.co/datasets/withmartian/routerbench)
focused on the largest file, `routerbench_raw.pkl`.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

Two equivalent entry points (pick whichever fits your workflow):

```bash
# Standalone Python script (CLI)
python routerbench_stats.py                          # downloads pickle on first run
python routerbench_stats.py --pkl data/routerbench_raw.pkl   # reuse a local copy
python routerbench_stats.py --no-plot                # skip the matplotlib figure

# Jupyter notebook (same nine steps, with narrative markdown)
jupyter notebook routerbench_stats.ipynb
```

Either entry point downloads the pickle (~1.1 GB) into `data/` the first time
it runs (cached afterwards) and then reports:

| Question | Answer |
|---|---|
| Number of distinct queries | **36,497** |
| Number of distinct dataset labels (raw `eval_name`) | **86** sub-tasks rolling up to **8** top-level benchmark families |
| Number of distinct models | **11** |
| Total inferences (complete query × model grid) | **401,467** |
| Per-inference performance | float in `[0, 1]`, mean `≈ 0.61` |
| Per-inference cost | USD, mean `≈ $0.0023`, range `[$4e-6, $0.05]` |

## References

1. Hu, Q.J. et al. *RouterBench: A Benchmark for Multi-LLM Routing System.*
   arXiv:2403.12031, 2024.
2. Hugging Face dataset card for
   [`withmartian/routerbench`](https://huggingface.co/datasets/withmartian/routerbench).
