"""
Prepare new datasets for semantic error slice experiments.

Datasets:
1. SST-2 (Stanford Sentiment Treebank)
2. Yelp Polarity
3. LegalBench or ECtHR (European Court of Human Rights) - legal domain
"""

import pandas as pd
from datasets import load_dataset
from pathlib import Path
import numpy as np

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

MAX_SAMPLES = 50000  # Limit per split


def prepare_agnews():
    """
    AG News: News classification (World, Sports, Business, Sci/Tech).
    Binarize to World (0) vs Business (2) for clearer semantic distinction.
    """
    print("\nLoading AG News...")
    dataset = load_dataset("fancyzhx/ag_news", trust_remote_code=True)

    # Filter to only World (0) and Business (2), relabel to 0/1
    def filter_and_relabel(split):
        texts = []
        labels = []
        for text, label in zip(split['text'], split['label']):
            if label == 0:  # World
                texts.append(text)
                labels.append(0)
            elif label == 2:  # Business
                texts.append(text)
                labels.append(1)
        return texts, labels

    train_texts, train_labels = filter_and_relabel(dataset['train'])
    test_texts, test_labels = filter_and_relabel(dataset['test'])

    train_df = pd.DataFrame({'text': train_texts, 'label': train_labels})
    test_df = pd.DataFrame({'text': test_texts, 'label': test_labels})

    # Sample if too large
    np.random.seed(42)
    if len(train_df) > MAX_SAMPLES:
        train_df = train_df.sample(n=MAX_SAMPLES, random_state=42)
    if len(test_df) > MAX_SAMPLES:
        test_df = test_df.sample(n=MAX_SAMPLES, random_state=42)

    print(f"AG News Train: {len(train_df)} samples")
    print(f"AG News Test: {len(test_df)} samples")
    print(f"Label distribution (train): {train_df['label'].value_counts().to_dict()}")

    train_df.to_csv(DATA_DIR / "agnews_train.csv", index=False)
    test_df.to_csv(DATA_DIR / "agnews_test.csv", index=False)

    print("Saved AG News to data/agnews_train.csv and data/agnews_test.csv")
    return train_df, test_df


def prepare_civil_comments():
    """
    Civil Comments: Toxicity detection.
    Binary: toxic (>=0.5 toxicity score) vs non-toxic.
    Strong semantic patterns expected (insults, threats, identity attacks).
    """
    print("\nLoading Civil Comments...")
    dataset = load_dataset("google/civil_comments", trust_remote_code=True)

    # Binarize toxicity: >= 0.5 is toxic
    train_data = dataset['train']

    # Sample first since dataset is huge (1.8M)
    np.random.seed(42)
    n_train = min(MAX_SAMPLES, len(train_data))
    train_indices = np.random.choice(len(train_data), n_train, replace=False)

    train_df = pd.DataFrame({
        'text': [train_data['text'][i] for i in train_indices],
        'label': [1 if train_data['toxicity'][i] >= 0.5 else 0 for i in train_indices]
    })

    # Use a portion of train as test (civil comments test set is unlabeled)
    test_indices = np.random.choice(len(train_data), min(MAX_SAMPLES, len(train_data)), replace=False)
    # Make sure no overlap with train
    test_indices = [i for i in test_indices if i not in set(train_indices)][:MAX_SAMPLES//2]

    test_df = pd.DataFrame({
        'text': [train_data['text'][i] for i in test_indices],
        'label': [1 if train_data['toxicity'][i] >= 0.5 else 0 for i in test_indices]
    })

    print(f"Civil Comments Train: {len(train_df)} samples")
    print(f"Civil Comments Test: {len(test_df)} samples")
    print(f"Label distribution (train): {train_df['label'].value_counts().to_dict()}")

    train_df.to_csv(DATA_DIR / "civil_comments_train.csv", index=False)
    test_df.to_csv(DATA_DIR / "civil_comments_test.csv", index=False)

    print("Saved Civil Comments to data/civil_comments_train.csv and data/civil_comments_test.csv")
    return train_df, test_df


def prepare_tweet_eval():
    """
    Tweet Eval Sentiment: Twitter sentiment analysis.
    3-class (negative, neutral, positive) -> binarize to negative vs positive.
    Short texts, informal language, emojis - different error patterns.
    """
    print("\nLoading Tweet Eval Sentiment...")
    dataset = load_dataset("cardiffnlp/tweet_eval", "sentiment", trust_remote_code=True)

    # Filter to only negative (0) and positive (2), relabel to 0/1
    def filter_and_relabel(split):
        texts = []
        labels = []
        for text, label in zip(split['text'], split['label']):
            if label == 0:  # Negative
                texts.append(text)
                labels.append(0)
            elif label == 2:  # Positive
                texts.append(text)
                labels.append(1)
        return texts, labels

    train_texts, train_labels = filter_and_relabel(dataset['train'])
    test_texts, test_labels = filter_and_relabel(dataset['test'])

    # Combine validation into train for more data
    val_texts, val_labels = filter_and_relabel(dataset['validation'])
    train_texts.extend(val_texts)
    train_labels.extend(val_labels)

    train_df = pd.DataFrame({'text': train_texts, 'label': train_labels})
    test_df = pd.DataFrame({'text': test_texts, 'label': test_labels})

    print(f"Tweet Eval Train: {len(train_df)} samples")
    print(f"Tweet Eval Test: {len(test_df)} samples")
    print(f"Label distribution (train): {train_df['label'].value_counts().to_dict()}")

    train_df.to_csv(DATA_DIR / "tweet_eval_train.csv", index=False)
    test_df.to_csv(DATA_DIR / "tweet_eval_test.csv", index=False)

    print("Saved Tweet Eval to data/tweet_eval_train.csv and data/tweet_eval_test.csv")
    return train_df, test_df


def main():
    """Prepare  datasets: AG News, Civil Comments, Tweet Eval"""

    results = {}

    # AG News
    try:
        agnews_train, agnews_test = prepare_agnews()
        results['agnews'] = (len(agnews_train), len(agnews_test))
    except Exception as e:
        print(f"AG News failed: {e}")
        results['agnews'] = None

    # Civil Comments
    try:
        civil_train, civil_test = prepare_civil_comments()
        results['civil_comments'] = (len(civil_train), len(civil_test))
    except Exception as e:
        print(f"Civil Comments failed: {e}")
        results['civil_comments'] = None

    # Tweet Eval
    try:
        tweet_train, tweet_test = prepare_tweet_eval()
        results['tweet_eval'] = (len(tweet_train), len(tweet_test))
    except Exception as e:
        print(f"Tweet Eval failed: {e}")
        results['tweet_eval'] = None

    print("\n" + "=" * 60)
    print("Summary - Additional Datasets")
    print("=" * 60)
    for name, counts in results.items():
        if counts:
            print(f"{name}: {counts[0]} train, {counts[1]} test")
        else:
            print(f"{name}: FAILED")

    return results


if __name__ == "__main__":
    import sys
    main()