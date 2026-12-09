"""
Generate static LLM features for new datasets.

This script runs the LLM feature extraction pipeline once for each dataset,
saving the results to static_llm_features/ for reuse across multiple runs.

Usage:
    python scripts/generate_static_llm_features.py --dataset sst2
    python scripts/generate_static_llm_features.py --dataset yelp
    python scripts/generate_static_llm_features.py --dataset ecthr
    python scripts/generate_static_llm_features.py --all
"""

import os
import sys
import argparse
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pandas as pd
import numpy as np
from dotenv import load_dotenv

load_dotenv()

# Check for API key
if not os.getenv("OPENAI_API_KEY"):
    print("ERROR: OPENAI_API_KEY not set. Please set it in .env or environment.")
    sys.exit(1)

import dspy
from llm_api_feature_extraction import SubthemeExtractor

STATIC_DIR = Path("static_llm_features")
STATIC_DIR.mkdir(exist_ok=True)

DATASET_CONFIGS = {
    "sst2": {
        "data_path": "data/sst2_train.csv",
        "output_path": STATIC_DIR / "sst2_llm_features.csv",
        "instruction": """Analyze this collection of movie review sentences to identify exactly five main recurring themes.
These themes should capture common aspects that reviewers focus on—such as acting quality,
plot elements, emotional impact, cinematography, or dialogue—reflecting patterns
in evaluative language and sentiment expression.
Include both explicit opinions and subtle evaluative cues in the text.
After identifying the five main themes, expand on each theme by identifying exactly five specific and coherent subthemes
that provide more detail and depth. Ensure each theme is accompanied by precisely five subthemes, with no overlaps or omissions.
Do not skip or summarize steps, and ensure the output strictly adheres to the required structure."""
    },
    "yelp": {
        "data_path": "data/yelp_polarity_50k_train.csv",
        "output_path": STATIC_DIR / "yelp_llm_features.csv",
        "instruction": """Analyze this collection of Yelp business reviews to identify exactly five main recurring themes.
These themes should capture common aspects that customers evaluate—such as food quality,
service quality, atmosphere/ambiance, value for money, or wait times—reflecting patterns
in evaluative language and customer experiences.
Include both explicit sentiments and nuanced cues embedded in the descriptions of businesses and services.
After identifying the five main themes, expand on each theme by identifying exactly five specific and coherent subthemes
that provide more detail and depth. Ensure each theme is accompanied by precisely five subthemes, with no overlaps or omissions.
Do not skip or summarize steps, and ensure the output strictly adheres to the required structure."""
    },
    "ecthr": {
        "data_path": "data/ecthr_train.csv",
        "output_path": STATIC_DIR / "ecthr_llm_features.csv",
        "instruction": """Analyze this collection of European Court of Human Rights case documents to identify exactly five main recurring themes.
These themes should capture common legal aspects and patterns—such as procedural violations,
fair trial concerns, evidence handling, detention conditions, or judicial reasoning—reflecting patterns
in legal language and argumentation.
Include both explicit legal claims and nuanced indicators of potential Article 6 violations.
After identifying the five main themes, expand on each theme by identifying exactly five specific and coherent subthemes
that provide more detail and depth. Ensure each theme is accompanied by precisely five subthemes, with no overlaps or omissions.
Do not skip or summarize steps, and ensure the output strictly adheres to the required structure."""
    }
}


def sample_texts(data_path: str, n_samples: int = 500, max_chars_per_text: int = 500) -> str:
    """Sample and concatenate texts for LLM analysis."""
    df = pd.read_csv(data_path)

    # Sample from both classes
    n_per_class = n_samples // 2

    pos_samples = df[df['label'] == 1].sample(n=min(n_per_class, len(df[df['label'] == 1])), random_state=42)
    neg_samples = df[df['label'] == 0].sample(n=min(n_per_class, len(df[df['label'] == 0])), random_state=42)

    samples = pd.concat([pos_samples, neg_samples]).sample(frac=1, random_state=42)

    # Truncate long texts and join
    texts = samples['text'].str[:max_chars_per_text].tolist()
    combined = "\n\n---\n\n".join(texts)

    print(f"Sampled {len(texts)} texts, total length: {len(combined)} chars")
    return combined


def generate_features(dataset: str):
    """Generate static LLM features for a dataset."""
    if dataset not in DATASET_CONFIGS:
        print(f"Unknown dataset: {dataset}")
        print(f"Available: {list(DATASET_CONFIGS.keys())}")
        return

    config = DATASET_CONFIGS[dataset]
    print(f"\n{'='*60}")
    print(f"Generating features for {dataset}")
    print(f"{'='*60}")

    # Check if already exists
    if config["output_path"].exists():
        print(f"Output already exists: {config['output_path']}")
        response = input("Overwrite? (y/N): ")
        if response.lower() != 'y':
            print("Skipping...")
            return

    # Load and sample texts
    print(f"Loading data from {config['data_path']}...")
    texts = sample_texts(config['data_path'])

    # Initialize DSPy with OpenAI
    print("Initializing LLM...")
    lm = dspy.LM('openai/gpt-4o-mini', max_tokens=4000)
    dspy.configure(lm=lm)

    # Extract themes
    print("Extracting themes (this may take a minute)...")
    extractor = SubthemeExtractor(max_retries=3)

    try:
        result = extractor(texts=texts, instruction=config['instruction'])
        themes = result.themes

        print(f"\nExtracted {len(themes)} themes:")
        for theme, subthemes in themes.items():
            print(f"  {theme}: {len(subthemes)} subthemes")

        # Save in the expected format
        with open(config['output_path'], 'w') as f:
            f.write("0\n")  # Cluster ID
            for theme, subthemes in themes.items():
                for subtheme in subthemes:
                    f.write(f"{subtheme}\n")

        print(f"\nSaved to {config['output_path']}")

    except Exception as e:
        print(f"ERROR: {e}")
        raise


def main():
    parser = argparse.ArgumentParser(description="Generate static LLM features for datasets")
    parser.add_argument("--dataset", type=str, choices=list(DATASET_CONFIGS.keys()),
                        help="Dataset to process")
    parser.add_argument("--all", action="store_true", help="Process all datasets")

    args = parser.parse_args()

    if args.all:
        for dataset in DATASET_CONFIGS:
            generate_features(dataset)
    elif args.dataset:
        generate_features(args.dataset)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
