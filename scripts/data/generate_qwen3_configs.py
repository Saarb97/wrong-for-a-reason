import yaml
import os

datasets = {
    "ade_corpus": {
        "train": "data/ade_corpus_train.csv",
        "test": "data/ade_corpus_test.csv",
        "static_features": "static_llm_features/ade_corpus_llm_features.csv"
    },
    "imdb": {
        "train": "data/imdb_train.csv",
        "test": "data/imdb_test.csv",
        "static_features": "static_llm_features/imdb_llm_features.csv"
    },
    "amazon": {
        "train": "data/amazon_polarity_50k_train.csv",
        "test": "data/amazon_polarity_50k_test.csv",
        "static_features": "static_llm_features/amazon_llm_features.csv"
    },
    "civil_comments": {
        "train": "data/civil_comments_train.csv",
        "test": "data/civil_comments_test.csv",
        "static_features": "static_llm_features/civil_comments_llm_features.csv"
    },
    "agnews": {
        "train": "data/agnews_train.csv",
        "test": "data/agnews_test.csv",
        "static_features": "static_llm_features/agnews_llm_features.csv"
    },
    "tweet_eval": {
        "train": "data/tweet_eval_train.csv",
        "test": "data/tweet_eval_test.csv",
        "static_features": "static_llm_features/tweet_eval_llm_features.csv"
    }
}

seeds = [42, 43, 44, 45, 46]

for ds_name, paths in datasets.items():
    for i, seed in enumerate(seeds):
        config_index = i + 1
        config = {
            "data": {
                "csv_path": "IGNORE_IF_OFFICIAL_USED.csv",
                "text_col": "text",
                "label_col": "label"
            },
            "model": {
                "name": "Qwen/Qwen3-1.7B-Base",
                "adapter": "hf_llama",
                "freeze_encoder": False,
                "max_len": 512,
                "batch_size": 32,
                "epochs": 12,
                "lr": 0.0002,
                "early_patience": 4
            },
            "pipe": {
                "do_clean": True,
                "do_cluster_pipeline": True,
                "single_cluster_ablation": True,
                "static_llm_features_path": paths["static_features"],
                "nli_sentence_batch_size": 128,
                "nli_max_pairs_per_batch": 2048,
                "target_n": 1000
            },
            "exp": {
                "seed": seed,
                "out_dir": f"runs/{ds_name}_{config_index}_qwen3_1.7b_lora_static",
                "official_train_path": paths["train"],
                "official_test_path": paths["test"],
                "train_n": 2000,
                "val_n": 1000,
                "reuse_saved_splits": True,
                "do_augmentation": True
            }
        }
        
        file_path = f"configs/{ds_name}_{config_index}_qwen3_1.7b_lora_static.yaml"
        with open(file_path, "w") as f:
            yaml.dump(config, f, default_flow_style=False)
        print(f"Generated {file_path}")
