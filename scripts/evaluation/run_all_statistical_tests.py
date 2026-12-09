#!/usr/bin/env python3
"""
Master orchestrator for all statistical analyses.
Runs all analysis scripts in sequence, tracks progress, and generates summary report.
"""

import subprocess
import sys
import time
from pathlib import Path
from datetime import datetime
import json

class AnalysisRunner:
    """Orchestrates execution of all statistical analysis scripts."""

    def __init__(self, output_dir="analysis_output"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.results = {}
        self.start_time = time.time()

    def run_script(self, name, script_path, args=None, description=""):
        """Run a single analysis script and track results."""
        print(f"\n{'='*80}")
        print(f"Running: {name}")
        print(f"Description: {description}")
        print(f"{'='*80}")

        cmd = [sys.executable, script_path]
        if args:
            cmd.extend(args)

        start = time.time()
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=3600  # 1 hour timeout per script
            )
            elapsed = time.time() - start

            # Save output
            output_file = self.output_dir / f"{name}_output.txt"
            with open(output_file, 'w') as f:
                f.write(f"STDOUT:\n{result.stdout}\n\nSTDERR:\n{result.stderr}")

            success = result.returncode == 0
            self.results[name] = {
                'success': success,
                'elapsed': elapsed,
                'returncode': result.returncode,
                'output_file': str(output_file)
            }

            if success:
                print(f"✓ {name} completed successfully in {elapsed:.1f}s")
            else:
                print(f"✗ {name} failed with code {result.returncode}")
                print(f"Error output saved to {output_file}")

            return success

        except subprocess.TimeoutExpired:
            print(f"✗ {name} timed out after 1 hour")
            self.results[name] = {'success': False, 'error': 'timeout'}
            return False
        except Exception as e:
            print(f"✗ {name} failed with exception: {e}")
            self.results[name] = {'success': False, 'error': str(e)}
            return False

    def generate_report(self):
        """Generate summary report."""
        elapsed_total = time.time() - self.start_time

        report = []
        report.append("\n" + "="*80)
        report.append("STATISTICAL ANALYSIS SUMMARY")
        report.append("="*80)
        report.append(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"Total runtime: {elapsed_total/60:.1f} minutes")
        report.append("")

        success_count = sum(1 for r in self.results.values() if r.get('success'))
        total_count = len(self.results)

        report.append(f"Results: {success_count}/{total_count} scripts succeeded")
        report.append("")
        report.append("="*80)
        report.append("PER-SCRIPT RESULTS")
        report.append("="*80)

        for name, result in self.results.items():
            status = "✓ PASS" if result.get('success') else "✗ FAIL"
            elapsed = result.get('elapsed', 0)
            report.append(f"{status:8s} | {name:40s} | {elapsed:6.1f}s")

        report.append("")
        report.append("="*80)
        report.append("OUTPUT FILES")
        report.append("="*80)
        report.append(f"Detailed outputs: {self.output_dir}")
        report.append("")
        report.append("Key outputs in figures/:")
        outputs = [
            ("figures", "table_stats_accuracy.csv"),
            ("figures", "table_stats_ece.csv"),
            ("figures", "table_stats_pr_auc.csv"),
            ("figures", "table_stats_macro_f1.csv"),
            ("figures", "paired_ci_protocol2_vs_lc.csv"),
            ("figures", "paired_ci_protocol3_vs_lc.csv"),
            ("figures", "per_seed_mcnemar.csv"),
            ("permutation_modernbert", "permutation_test_summary.csv"),
            ("figures", "slice_coherence_metrics.csv"),
            ("figures", "confidence_profile_table.csv"),
            ("figures", "metamodel_calibration_table.csv"),
        ]
        for dir_name, f in outputs:
            path = Path(dir_name) / f
            exists = "✓" if path.exists() else "✗"
            report.append(f"  {exists} {dir_name}/{f}")

        report_text = "\n".join(report)
        print(report_text)

        # Save report
        report_file = self.output_dir / "analysis_report.txt"
        with open(report_file, 'w') as f:
            f.write(report_text)

        # Save JSON
        json_file = self.output_dir / "analysis_results.json"
        with open(json_file, 'w') as f:
            json.dump(self.results, f, indent=2)

        print(f"\nFull report saved to: {report_file}")
        return success_count == total_count


def main():
    """Run all statistical analysis scripts in order."""

    runner = AnalysisRunner(output_dir="analysis_output")

    # Define all analyses to run
    analyses = [
        {
            'name': '01_compute_all_table_stats',
            'script': 'src/statistics/compute_all_table_stats.py',
            'args': [],
            'description': 'Main paper tables (accuracy, F1, PR-AUC, ECE) with paired t-tests'
        },
        {
            'name': '02_per_seed_mcnemar',
            'script': 'src/statistics/per_seed_mcnemar.py',
            'args': [],
            'description': 'Per-seed McNemar test (Protocol II vs LC)'
        },
        {
            'name': '03_aggregated_mcnemar',
            'script': 'src/statistics/aggregated_mcnemar.py',
            'args': ['--filter', 'static'],
            'description': 'Aggregated McNemar across runs (all method pairs)'
        },
        {
            'name': '04_permutation_test_lift',
            'script': 'src/statistics/permutation_test_lift.py',
            'args': ['--pattern', 'runs/*_static/', '--n_permutations', '1000', '--top_k', '5'],
            'description': 'Permutation test for semantic lift (non-random clustering)'
        },
        {
            'name': '05_extract_prauc_table',
            'script': 'src/statistics/extract_prauc_table.py',
            'args': [],
            'description': 'PR-AUC supplementary table'
        },
        {
            'name': '06_compute_ece_table',
            'script': 'src/statistics/compute_ece_table.py',
            'args': [],
            'description': 'ECE calibration table'
        },
        {
            'name': '07_bootstrap_analysis',
            'script': 'src/statistics/bootstrap_analysis.py',
            'args': ['--filter', 'static'],
            'description': 'Bootstrap CIs and Cohen\'s h effect sizes'
        },
        {
            'name': '08_confidence_profile_analysis',
            'script': 'src/analysis/confidence_profile_analysis.py',
            'args': [],
            'description': 'Hardness trap quantification (confidence profiles)'
        },
        {
            'name': '09_slice_coherence_metrics',
            'script': 'src/statistics/slice_coherence_metrics.py',
            'args': [],
            'description': 'Seed stability and embedding coherence'
        },
        {
            'name': '10_analyze_feature_ablation',
            'script': 'src/analysis/analyze_feature_ablation.py',
            'args': [],
            'description': 'Feature ablation (full vs LLM-only vs NLP-only)'
        },
        {
            'name': '11_metamodel_calibration',
            'script': 'src/analysis/metamodel_calibration_analysis.py',
            'args': [],
            'description': 'Meta-model discrimination and calibration'
        },
        {
            'name': '12_test_specificity',
            'script': 'src/analysis/test_specificity_analysis.py',
            'args': [],
            'description': 'Test-set specificity analysis (paired + one-sample t-tests)'
        },
        {
            'name': '13_civil_comments_ambiguity',
            'script': 'src/analysis/civil_comments_annotation_ambiguity.py',
            'args': ['--run_pattern', 'runs/civil_comments_*_static'],
            'description': 'Civil Comments annotation ambiguity (KS test, Mann-Whitney)'
        }
    ]

    # Run all analyses
    print(f"\nRunning {len(analyses)} statistical analysis scripts...")
    print(f"Output directory: {runner.output_dir}")

    for analysis in analyses:
        runner.run_script(
            name=analysis['name'],
            script_path=analysis['script'],
            args=analysis.get('args'),
            description=analysis['description']
        )

    # Generate report
    all_passed = runner.generate_report()

    # Exit with appropriate code
    sys.exit(0 if all_passed else 1)


if __name__ == '__main__':
    main()
