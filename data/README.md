Place the following CSV files in this directory. Each file must have `text` and `label` columns.

| File | Source | Rows (approx) |
|------|--------|---------------|
| `imdb_train.csv`, `imdb_test.csv` | [IMDB Reviews](https://huggingface.co/datasets/stanfordnlp/imdb) | 25,000 each |
| `ade_corpus_train.csv`, `ade_corpus_test.csv` | [ADE Corpus V2](https://huggingface.co/datasets/SetFit/ade_corpus_v2_classification) | ~20,000 / ~5,000 |
| `agnews_train.csv`, `agnews_test.csv` | [AG News](https://huggingface.co/datasets/sh0416/ag_news) (binarized: World+Sports vs Sci/Tech+Business) | 50,000 subsample / 7.600~ |
| `amazon_polarity_50k_train.csv`, `amazon_polarity_50k_test.csv` | [Amazon Polarity](https://huggingface.co/datasets/mteb/amazon_polarity) (50k subsample) | 50,000 each |
| `civil_comments_train.csv`, `civil_comments_test.csv` | [Civil Comments](https://huggingface.co/datasets/google/civil_comments) (binarized at toxicity >= 0.5) | ~50,000 / ~50,000 |
| `tweet_eval_train.csv`, `tweet_eval_test.csv` | [TweetEval Sentiment](https://huggingface.co/datasets/tweet_eval) (binarized: positive vs negative) | ~25,000 / ~6,000 |

### Preprocessing

Use `scripts/prepare_datasets.py` to download and prepare all datasets automatically:

```bash
python scripts/prepare_datasets.py
```

This script downloads from HuggingFace, applies binarization where needed, and saves CSVs.