import yaml

# Base configuration from agnews_test_multiclass.yaml
base_config = {
    'data': {
        'csv_path': 'IGNORE_IF_OFFICIAL_USED.csv',
        'text_col': 'text',
        'label_col': 'label'
    },
    'model': {
        'name': 'distilbert/distilroberta-base',
        'adapter': 'hf_bert',
        'freeze_encoder': False,
        'max_len': 512,
        'batch_size': 32,
        'epochs': 12,
        'lr': 2.0e-05,
        'early_patience': 4
    },
    'pipe': {
        'do_clean': True,
        'do_cluster_pipeline': True,
        'embeddings_parquet': 'clusters/full_embeddings.parquet',
        'diagnostics_json': 'clusters/cluster_diagnostics.json',
        'embed_recompute': False,
        'max_workers': 50,
        'max_requests_per_minute': 3000,
        'time_window': 62,
        'static_llm_features_path': 'static_llm_features/agnews_llm_features.csv',
        'umap': {
            'enabled': True,
            'n_components': 30,
            'n_neighbors': 30,
            'min_dist': 0.1,
            'metric': 'cosine',
            'random_state': 42
        },
        'kmeans': {
            'k_list': [1],
            'n_init': 10,
            'random_state': 42
        },
        'single_cluster_ablation': True,
        'llm_instruction': (
            "Analyze this collection of news articles to identify exactly five main recurring themes.\n"
            "These are news articles from World News, Sports, Business, or Sci/Tech categories.\n"
            "Focus on aspects like geographic regions, types of events, writing style, and domain-specific terminology.\n"
            "After identifying the five main themes, expand on each theme by identifying exactly five specific and coherent subthemes\n"
            "that provide more detail and depth. Ensure each theme is accompanied by precisely five subthemes, with no overlaps or omissions.\n"
            "Do not skip or summarize steps, and ensure the output strictly adheres to the required structure.\n"
        ),
        'openai_model': 'gpt-4o-mini'
    },
    'exp': {
        'train_n': 2000,
        'val_n': 1000,
        'reuse_saved_splits': True,
        'do_augmentation': True,
        'official_train_path': 'data/agnews_multiclass_train.csv',
        'official_test_path': 'data/agnews_multiclass_test.csv'
    }
}

for i in range(1, 16):
    config = base_config.copy()
    config['exp'] = base_config['exp'].copy()
    config['exp']['seed'] = 41 + i
    config['exp']['out_dir'] = f'runs/ag_mc_{i}_static'
    
    config_path = f'configs/ag_mc_{i}_static.yaml'
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    print(f"Created {config_path}")
