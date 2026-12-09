"""
Generate config files for runs 2-15 for new datasets.
Run this after confirming lift values are good.
"""

import yaml
from pathlib import Path


def generate_configs(base_config: str, dataset_name: str, num_runs: int = 15):
    """Generate config files for multiple runs."""

    # Load base config
    with open(base_config, 'r') as f:
        config = yaml.safe_load(f)

    configs_dir = Path("configs")

    for run_id in range(2, num_runs + 1):
        # Update seed and output directory
        config['exp']['seed'] = 41 + run_id  # Seeds: 43, 44, 45, ...
        config['exp']['out_dir'] = f"runs/{dataset_name}_{run_id}_static"

        # Save config
        config_path = configs_dir / f"{dataset_name}_{run_id}_static.yaml"
        with open(config_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)

        print(f"Created {config_path}")


def main():
    datasets = [
        ("configs/sst2_1_static.yaml", "sst2"),
        ("configs/yelp_1_static.yaml", "yelp"),
        ("configs/ecthr_1_static.yaml", "ecthr"),
    ]

    for base_config, dataset_name in datasets:
        if Path(base_config).exists():
            print(f"\nGenerating configs for {dataset_name}...")
            generate_configs(base_config, dataset_name)
        else:
            print(f"WARNING: {base_config} not found, skipping {dataset_name}")


if __name__ == "__main__":
    main()
