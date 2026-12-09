# Wrong for a Reason: Semantic Attribution of Systematic Errors in Text Classifiers

Code, configurations, pre-computed features, per-run results, paper sources and the **extended version with the full appendix** for our KDD 2027 paper (Buium, Rokach, Shapira).

- Extended version (all appendices): [`paper/extended.pdf`](paper/extended.pdf), source in `paper/`.
- Proceedings version: [`paper/camera_ready.pdf`](paper/camera_ready.pdf).

## Layout

```
src/                  pipeline (experiment_main.py), selection methods, proxy model, statistics, analyses, plotting
adapters/             model adapters (DistilRoBERTa, ModernBERT, Llama)
configs/              YAML experiment configs (dataset x seed x variant)
static_llm_features/  pre-computed LLM concept features, so no API access is needed
scripts/              dataset preparation, config generation, weak-label (silver auditor) tools, statistics runners
data/                 dataset notes (the datasets themselves are not redistributed)
results/
  per_run_summaries/  aug_baselines_summary.csv of every run (all accuracies in the paper)
  tables/             builders and outputs of the camera-ready tables (Table 1, TOST/CI, weak supervision, permutation reruns, appendix tables)
paper/                LaTeX sources and PDFs (proceedings and extended version)
```

## Setup

```bash
conda create -n semantic_slices python=3.11 -y && conda activate semantic_slices
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126   # match your CUDA
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -c "import nltk; nltk.download('punkt'); nltk.download('averaged_perceptron_tagger')"
```

Tested on one NVIDIA RTX 6000 (24 GB) with 60 GB RAM. A full reproduction of the main study (six datasets, 15 seeds) takes on the order of 90 GPU hours.

## Data

The datasets are not redistributed; each keeps the terms of its source. `python scripts/prepare_datasets.py` downloads and prepares them (see `data/README.md` for sources and formats). Pre-computed embeddings and the NLI cache are not part of this repository.

## Running

```bash
python -u src/experiment_main.py --config configs/imdb_1_static.yaml    # one dataset, one seed
for ds in imdb ade_corpus agnews amazon civil_comments tweet_eval; do   # all runs of the main study
  for seed in $(seq 1 15); do python -u src/experiment_main.py --config configs/${ds}_${seed}_static.yaml; done
done
```

Each run writes `runs/<name>/aug_baselines_summary.csv` (accuracy of every selection method). The LLM concept features in `static_llm_features/` are used automatically (`static_llm_features_path` in each config), so no OpenAI access is required. Variants: `*_modernbert_static` (ModernBERT backbone), `*_target500_static` / `*_target2000_static` (budget), `*_only_llm` / `*_only_nlp` (feature ablation).

## Reproducing tables

- Main tables: the scripts in `src/statistics/` and `src/analysis/` (for example `compute_all_table_stats.py`, `bootstrap_analysis.py`, `permutation_test_lift.py`, `analyze_feature_ablation.py`).
- Camera-ready tables: see `results/tables/*`. The builders expect the run summaries under `runs/`; link them with `ln -s results/per_run_summaries runs`. The CSV outputs of the builders are included.
- Weak supervision: `scripts/silver_auditor/` and `results/tables/weak_tables_a4/`.

## License

Code: MIT (`LICENSE-MIT`). Paper text, appendices, figures and result tables: CC BY 4.0 (`LICENSE-CC-BY-4.0`). See `LICENSE.md`. Datasets and LLM-generated outputs keep the terms of their sources.
