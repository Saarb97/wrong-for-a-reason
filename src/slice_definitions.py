"""
Unified Error Slice Definitions and Computation Module.

This module provides a standardized taxonomy for defining, computing, and
analyzing error slices across different datasets and experiments.

Slice Naming Convention:
    {Method}{Stringency}[{Count}]

    Methods:
        S = Single (one feature)
        U = Union (OR of multiple features)
        I = Intersection (AND of multiple features)
        A = Aggregate (sum of normalized scores)

    Stringency:
        L = Loose (50th percentile)
        M = Moderate (75th percentile)
        T = Strict/Tight (90th percentile)

    Count (for U/I/A methods):
        Number of features used (e.g., 3, 5, 10)

Examples:
    ST    = Single feature, Strict (top 10%)
    SM    = Single feature, Moderate (top 25%)
    AM3   = Aggregate of 3 features, Moderate
    IT3   = Intersection of 3 features, Strict
    UM10  = Union of 10 features, Moderate
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Dict, Tuple
import numpy as np
import pandas as pd
from pathlib import Path
import json


# Quality gate for multi-feature aggregate slices
# Ensures slices have meaningful cumulative risk, not just percentile threshold
# This is consistent with error_slice_analysis.py secondary filter
MIN_AGGREGATE_SCORE = 0.3


class SliceMethod(Enum):
    """Methods for defining error slices."""
    SINGLE = "S"       # Single feature above threshold
    UNION = "U"        # OR: any of N features above threshold
    INTERSECTION = "I" # AND: all of N features above threshold
    AGGREGATE = "A"    # Sum of normalized feature scores above threshold

    @property
    def description(self) -> str:
        descriptions = {
            "S": "single feature",
            "U": "union (any of)",
            "I": "intersection (all of)",
            "A": "aggregate score"
        }
        return descriptions[self.value]


class SliceStringency(Enum):
    """Threshold stringency levels for slice definitions."""
    LOOSE = ("L", 50)
    MODERATE = ("M", 75)
    STRICT = ("T", 90)

    def __init__(self, code: str, percentile: int):
        self._code = code
        self._percentile = percentile

    @property
    def code(self) -> str:
        return self._code

    @property
    def percentile(self) -> int:
        return self._percentile

    @property
    def coverage_pct(self) -> int:
        """Expected coverage percentage."""
        return 100 - self._percentile


@dataclass
class SliceDefinition:
    """
    Unified error slice definition.

    Attributes:
        method: How to combine features (SINGLE, UNION, INTERSECTION, AGGREGATE)
        stringency: Threshold level (LOOSE, MODERATE, STRICT)
        feature_count: Number of features to use (for multi-feature methods)
        feature_source: Which correlation to use ('error_correlation_rho' or 'shap')
    """
    method: SliceMethod
    stringency: SliceStringency
    feature_count: int = 1
    feature_source: str = 'error_correlation_rho'

    def __post_init__(self):
        # Single method always uses 1 feature
        if self.method == SliceMethod.SINGLE:
            self.feature_count = 1

    @property
    def name(self) -> str:
        """Generate canonical slice name (e.g., ST, AM3)."""
        base = f"{self.method.value}{self.stringency.code}"
        if self.method in (SliceMethod.UNION, SliceMethod.INTERSECTION, SliceMethod.AGGREGATE):
            base += str(self.feature_count)
        return base

    @property
    def description(self) -> str:
        """Human-readable description for paper/reports."""
        pct = self.stringency.coverage_pct
        if self.method == SliceMethod.SINGLE:
            return f"top {pct}% of highest-correlated feature"
        elif self.method == SliceMethod.UNION:
            return f"top {pct}% of any of {self.feature_count} features"
        elif self.method == SliceMethod.INTERSECTION:
            return f"top {pct}% of all {self.feature_count} features"
        elif self.method == SliceMethod.AGGREGATE:
            return f"aggregate score (top-{self.feature_count}) in top {pct}%"
        return self.name

    def to_dict(self) -> dict:
        """Serialize to dictionary."""
        return {
            'name': self.name,
            'method': self.method.value,
            'stringency': self.stringency.code,
            'percentile': self.stringency.percentile,
            'feature_count': self.feature_count,
            'feature_source': self.feature_source,
            'description': self.description
        }

    @classmethod
    def from_name(cls, name: str) -> 'SliceDefinition':
        """Parse canonical name back to SliceDefinition."""
        method_char = name[0]
        stringency_char = name[1]
        count = int(name[2:]) if len(name) > 2 else 1

        method_map = {v.value: v for v in SliceMethod}
        stringency_map = {v.code: v for v in SliceStringency}

        return cls(
            method=method_map[method_char],
            stringency=stringency_map[stringency_char],
            feature_count=count
        )


@dataclass
class SliceResult:
    """
    Results for a computed slice.

    Contains both the slice definition and all computed metrics.
    """
    definition: SliceDefinition
    dataset: str
    run: int

    # Slice composition
    mask: np.ndarray = field(repr=False)  # Boolean mask of slice membership
    top_features: List[str] = field(default_factory=list)

    # Core metrics
    slice_size: float = 0.0           # Fraction of test set in slice
    slice_error_rate: float = 0.0     # P(error | in slice) = precision
    base_error_rate: float = 0.0      # Overall error rate
    lift: float = 0.0                 # slice_error_rate / base_error_rate
    recall: float = 0.0               # P(in slice | error) = coverage of errors

    # Overlap with selection methods
    lc_overlap: float = 0.0           # Jaccard with LC selections
    det_overlap: float = 0.0          # Jaccard with deterministic selections
    lc_n: int = 0                     # Number of LC selections in slice
    det_n: int = 0                    # Number of det selections in slice

    # Per-method accuracy on this slice
    method_accuracies: Dict[str, float] = field(default_factory=dict)
    method_improvements: Dict[str, float] = field(default_factory=dict)

    @property
    def slice_name(self) -> str:
        return self.definition.name

    @property
    def n_samples(self) -> int:
        return int(self.mask.sum()) if self.mask is not None else 0

    def to_dict(self) -> dict:
        """Serialize to dictionary for CSV output."""
        result = {
            'dataset': self.dataset,
            'run': self.run,
            'slice_name': self.slice_name,
            'slice_method': self.definition.method.value,
            'stringency': self.definition.stringency.code,
            'percentile': self.definition.stringency.percentile,
            'feature_count': self.definition.feature_count,
            'top_features': json.dumps(self.top_features),
            'slice_description': self.definition.description,
            'n_samples': self.n_samples,
            'slice_size': self.slice_size,
            'slice_error_rate': self.slice_error_rate,
            'base_error_rate': self.base_error_rate,
            'lift': self.lift,
            'recall': self.recall,
            'lc_overlap': self.lc_overlap,
            'det_overlap': self.det_overlap,
            'lc_n': self.lc_n,
            'det_n': self.det_n,
        }

        # Add per-method accuracies
        for method, acc in self.method_accuracies.items():
            result[f'{method}_acc'] = acc

        # Add per-method improvements
        for method, imp in self.method_improvements.items():
            result[f'{method}_improvement'] = imp

        return result


def load_feature_ranking(
    exp_dir: Path,
    source: str = 'error_correlation_rho'
) -> Optional[pd.DataFrame]:
    """
    Load feature ranking from experiment directory.

    Args:
        exp_dir: Path to experiment directory
        source: Which metric to rank by ('error_correlation_rho' or 'shap')

    Returns:
        DataFrame with columns: feature, correlation, direction, p_value
        Sorted by absolute correlation descending.
    """
    reliability_file = exp_dir / "clusters" / "results" / "0_feature_reliability.csv"
    shap_file = exp_dir / "clusters" / "results" / "0_shap_direction.csv"

    if source == 'error_correlation_rho' and reliability_file.exists():
        df = pd.read_csv(reliability_file)

        # Filter to significant correlations
        if 'p_value' in df.columns:
            df = df[df['p_value'] < 0.05].copy()

        if len(df) == 0:
            return None

        result = pd.DataFrame({
            'feature': df['feature'],
            'correlation': df['error_correlation_rho'],
            'abs_correlation': df['error_correlation_rho'].abs(),
            'direction': df['error_correlation_rho'].apply(lambda x: 'high' if x > 0 else 'low'),
            'p_value': df.get('p_value', 0.0),
            'risk_ratio': df.get('risk_ratio', 1.0)
        })

        return result.sort_values('abs_correlation', ascending=False).reset_index(drop=True)

    elif shap_file.exists():
        df = pd.read_csv(shap_file)

        result = pd.DataFrame({
            'feature': df['Feature'],
            'correlation': df.get('abs_median_SHAP', 1.0),
            'abs_correlation': df.get('abs_median_SHAP', 1.0),
            'direction': df['dir'],
            'p_value': 0.0,
            'risk_ratio': 1.0
        })

        return result.sort_values('abs_correlation', ascending=False).reset_index(drop=True)

    return None


def compute_slice_mask(
    test_df: pd.DataFrame,
    feature_df: pd.DataFrame,
    definition: SliceDefinition
) -> Tuple[np.ndarray, List[str]]:
    """
    Compute the boolean mask for a slice definition.

    Args:
        test_df: Test data with feature columns
        feature_df: Feature ranking from load_feature_ranking()
        definition: SliceDefinition specifying how to compute slice

    Returns:
        Tuple of (mask array, list of feature names used)
    """
    n_features = min(definition.feature_count, len(feature_df))
    top_features = feature_df.head(n_features)
    feature_names = top_features['feature'].tolist()
    percentile = definition.stringency.percentile

    n_samples = len(test_df)

    if definition.method == SliceMethod.SINGLE:
        # Single feature: top percentile of highest-correlated feature
        feat = feature_names[0]
        direction = top_features.iloc[0]['direction']

        if feat not in test_df.columns:
            return np.zeros(n_samples, dtype=bool), feature_names

        values = test_df[feat].fillna(0)
        threshold = np.percentile(values, percentile)

        if direction == 'high':
            mask = values >= threshold
        else:
            # For 'low' direction, we want samples BELOW a low percentile
            threshold = np.percentile(values, 100 - percentile)
            mask = values <= threshold

    elif definition.method == SliceMethod.UNION:
        # Union: ANY feature above threshold
        mask = np.zeros(n_samples, dtype=bool)

        for i, feat in enumerate(feature_names):
            if feat not in test_df.columns:
                continue

            direction = top_features.iloc[i]['direction']
            values = test_df[feat].fillna(0)

            if direction == 'high':
                threshold = np.percentile(values, percentile)
                mask |= (values >= threshold)
            else:
                threshold = np.percentile(values, 100 - percentile)
                mask |= (values <= threshold)

    elif definition.method == SliceMethod.INTERSECTION:
        # Intersection: ALL features above threshold
        mask = np.ones(n_samples, dtype=bool)

        for i, feat in enumerate(feature_names):
            if feat not in test_df.columns:
                mask &= False
                continue

            direction = top_features.iloc[i]['direction']
            values = test_df[feat].fillna(0)

            if direction == 'high':
                threshold = np.percentile(values, percentile)
                mask &= (values >= threshold)
            else:
                threshold = np.percentile(values, 100 - percentile)
                mask &= (values <= threshold)

    elif definition.method == SliceMethod.AGGREGATE:
        # Aggregate: sum of normalized risk scores
        scores = np.zeros(n_samples)
        valid_features = 0

        for i, feat in enumerate(feature_names):
            if feat not in test_df.columns:
                continue

            direction = top_features.iloc[i]['direction']
            values = test_df[feat].fillna(0)

            # Normalize to percentile rank [0, 1]
            if direction == 'high':
                # Higher values = higher risk
                risk = values.rank(pct=True)
            else:
                # Lower values = higher risk (invert)
                risk = 1 - values.rank(pct=True)

            scores += risk
            valid_features += 1

        if valid_features > 0:
            scores /= valid_features  # Normalize by number of features

        threshold = np.percentile(scores, percentile)
        # Apply both percentile threshold AND minimum quality gate
        # This ensures slices have meaningful cumulative risk, consistent
        # with secondary filters in error_slice_analysis.py
        mask = (scores >= threshold) & (scores > MIN_AGGREGATE_SCORE)

    else:
        mask = np.zeros(n_samples, dtype=bool)

    return mask, feature_names


def compute_slice(
    exp_dir: Path,
    definition: SliceDefinition,
    test_df: Optional[pd.DataFrame] = None,
    feature_df: Optional[pd.DataFrame] = None,
    predictions: Optional[Dict[str, pd.DataFrame]] = None,
    lc_mask: Optional[np.ndarray] = None,
    det_mask: Optional[np.ndarray] = None
) -> Optional[SliceResult]:
    """
    Compute a slice and all its metrics for an experiment.

    Args:
        exp_dir: Path to experiment directory
        definition: SliceDefinition to compute
        test_df: Optional pre-loaded test dataframe
        feature_df: Optional pre-loaded feature ranking
        predictions: Optional dict of method -> predictions dataframe
        lc_mask: Optional boolean mask of LC-selected samples
        det_mask: Optional boolean mask of deterministic-selected samples

    Returns:
        SliceResult with all metrics, or None if computation fails
    """
    # Load test data if not provided
    if test_df is None:
        test_file = exp_dir / "test.csv"
        if not test_file.exists():
            return None
        test_df = pd.read_csv(test_file)

    # Load feature ranking if not provided
    if feature_df is None:
        feature_df = load_feature_ranking(exp_dir, definition.feature_source)
        if feature_df is None:
            return None

    # Load predictions if not provided
    if predictions is None:
        predictions = {}
        pred_files = {
            'baseline': 'preds_baseline_no_aug.csv',
            'lc': 'preds_aug_lc.csv',
            'deterministic': 'preds_aug_deterministic.csv',
            'mix50': 'preds_aug_mix50.csv',
            'random': 'preds_aug_random.csv',
            'det_basic_shap': 'preds_aug_det_basic_shap.csv'
        }
        for method, filename in pred_files.items():
            pred_path = exp_dir / filename
            if pred_path.exists():
                predictions[method] = pd.read_csv(pred_path)

    if 'baseline' not in predictions:
        return None

    # Compute slice mask
    mask, top_features = compute_slice_mask(test_df, feature_df, definition)

    # Get baseline errors
    baseline_preds = predictions['baseline']
    baseline_errors = (baseline_preds['pred'] != baseline_preds['label']).values

    n_samples = len(test_df)
    n_slice = mask.sum()

    # Core metrics
    slice_size = n_slice / n_samples if n_samples > 0 else 0
    base_error_rate = baseline_errors.mean()

    if n_slice > 0:
        slice_error_rate = baseline_errors[mask].mean()
        lift = slice_error_rate / (base_error_rate + 1e-9)
        recall = baseline_errors[mask].sum() / (baseline_errors.sum() + 1e-9)
    else:
        slice_error_rate = 0
        lift = 0
        recall = 0

    # Overlap metrics
    lc_overlap = 0.0
    det_overlap = 0.0
    lc_n = 0
    det_n = 0

    if lc_mask is not None:
        intersection = (mask & lc_mask).sum()
        union = (mask | lc_mask).sum()
        lc_overlap = intersection / union if union > 0 else 0
        lc_n = (mask & lc_mask).sum()

    if det_mask is not None:
        intersection = (mask & det_mask).sum()
        union = (mask | det_mask).sum()
        det_overlap = intersection / union if union > 0 else 0
        det_n = (mask & det_mask).sum()

    # Per-method accuracy on slice
    method_accuracies = {}
    method_improvements = {}
    baseline_slice_acc = 0.0

    if n_slice > 0:
        for method, preds_df in predictions.items():
            preds = preds_df['pred'].values[mask]
            labels = preds_df['label'].values[mask]
            acc = (preds == labels).mean() * 100
            method_accuracies[method] = acc

            if method == 'baseline':
                baseline_slice_acc = acc

        # Compute improvements over baseline
        for method, acc in method_accuracies.items():
            if method != 'baseline':
                method_improvements[method] = acc - baseline_slice_acc

    # Extract dataset and run from path
    exp_name = exp_dir.name
    parts = exp_name.rsplit('_', 2)
    if len(parts) >= 2:
        run = int(parts[-2]) if parts[-2].isdigit() else 0
        dataset = '_'.join(parts[:-2]) if len(parts) > 2 else parts[0]
    else:
        dataset = exp_name
        run = 0

    return SliceResult(
        definition=definition,
        dataset=dataset,
        run=run,
        mask=mask,
        top_features=top_features,
        slice_size=slice_size,
        slice_error_rate=slice_error_rate,
        base_error_rate=base_error_rate,
        lift=lift,
        recall=recall,
        lc_overlap=lc_overlap,
        det_overlap=det_overlap,
        lc_n=lc_n,
        det_n=det_n,
        method_accuracies=method_accuracies,
        method_improvements=method_improvements
    )


# =============================================================================
# STANDARD SLICE CONFIGURATIONS
# =============================================================================

# Primary slices for paper (most interpretable)
PRIMARY_SLICES = [
    SliceDefinition(SliceMethod.SINGLE, SliceStringency.STRICT),   # ST
    SliceDefinition(SliceMethod.SINGLE, SliceStringency.MODERATE), # SM
    SliceDefinition(SliceMethod.AGGREGATE, SliceStringency.MODERATE, 3),  # AM3
]

# Secondary slices for ablation
ABLATION_SLICES = [
    SliceDefinition(SliceMethod.AGGREGATE, SliceStringency.STRICT, 3),    # AT3
    SliceDefinition(SliceMethod.INTERSECTION, SliceStringency.MODERATE, 3), # IM3
    SliceDefinition(SliceMethod.UNION, SliceStringency.MODERATE, 10),     # UM10
]

# Full slice suite for comprehensive analysis
ALL_SLICES = [
    # Single feature
    SliceDefinition(SliceMethod.SINGLE, SliceStringency.LOOSE),
    SliceDefinition(SliceMethod.SINGLE, SliceStringency.MODERATE),
    SliceDefinition(SliceMethod.SINGLE, SliceStringency.STRICT),

    # Aggregate (top-3)
    SliceDefinition(SliceMethod.AGGREGATE, SliceStringency.LOOSE, 3),
    SliceDefinition(SliceMethod.AGGREGATE, SliceStringency.MODERATE, 3),
    SliceDefinition(SliceMethod.AGGREGATE, SliceStringency.STRICT, 3),

    # Aggregate (top-5)
    SliceDefinition(SliceMethod.AGGREGATE, SliceStringency.MODERATE, 5),
    SliceDefinition(SliceMethod.AGGREGATE, SliceStringency.STRICT, 5),

    # Intersection
    SliceDefinition(SliceMethod.INTERSECTION, SliceStringency.MODERATE, 3),
    SliceDefinition(SliceMethod.INTERSECTION, SliceStringency.LOOSE, 3),

    # Union
    SliceDefinition(SliceMethod.UNION, SliceStringency.MODERATE, 10),
    SliceDefinition(SliceMethod.UNION, SliceStringency.STRICT, 10),
]

# Quick reference mapping
SLICE_CONFIGS = {s.name: s for s in ALL_SLICES}


def get_slice_by_name(name: str) -> SliceDefinition:
    """Get a slice definition by its canonical name."""
    if name in SLICE_CONFIGS:
        return SLICE_CONFIGS[name]
    return SliceDefinition.from_name(name)


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def results_to_dataframe(results: List[SliceResult]) -> pd.DataFrame:
    """Convert list of SliceResults to a DataFrame."""
    if not results:
        return pd.DataFrame()

    rows = [r.to_dict() for r in results]
    return pd.DataFrame(rows)


def summarize_by_slice(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate slice results across runs.

    Groups by dataset and slice_name, computing mean/std of metrics.
    """
    if df.empty:
        return df

    # Identify metric columns (not grouping columns)
    group_cols = ['dataset', 'slice_name', 'slice_method', 'stringency',
                  'percentile', 'feature_count', 'slice_description']
    metric_cols = [c for c in df.columns if c not in group_cols + ['run', 'top_features', 'n_samples']]

    # Aggregate
    agg_dict = {col: ['mean', 'std', 'count'] for col in metric_cols if col in df.columns}

    summary = df.groupby(['dataset', 'slice_name']).agg(agg_dict)
    summary.columns = ['_'.join(col).strip() for col in summary.columns]
    summary = summary.reset_index()

    # Add slice description back
    slice_desc = df.groupby(['dataset', 'slice_name'])['slice_description'].first()
    summary = summary.merge(slice_desc.reset_index(), on=['dataset', 'slice_name'])

    return summary


def print_slice_summary(results: List[SliceResult], title: str = "Slice Analysis Summary"):
    """Print a formatted summary of slice results."""
    if not results:
        print("No results to display.")
        return

    df = results_to_dataframe(results)

    print(f"\n{'=' * 90}")
    print(f"{title}")
    print(f"{'=' * 90}")

    for dataset in df['dataset'].unique():
        ds_df = df[df['dataset'] == dataset]
        print(f"\n### {dataset.upper()} ###")
        print(f"{'Slice':<8} {'Coverage':>10} {'Lift':>8} {'Recall':>8} {'LC Ovlp':>10} {'Det Δ':>8} {'LC Δ':>8}")
        print("-" * 70)

        for _, row in ds_df.groupby('slice_name').agg({
            'slice_size': 'mean',
            'lift': 'mean',
            'recall': 'mean',
            'lc_overlap': 'mean'
        }).reset_index().iterrows():
            slice_name = row['slice_name']

            # Get improvement columns
            det_imp = ds_df[ds_df['slice_name'] == slice_name].get('deterministic_improvement', pd.Series([0])).mean()
            lc_imp = ds_df[ds_df['slice_name'] == slice_name].get('lc_improvement', pd.Series([0])).mean()

            print(f"{slice_name:<8} {row['slice_size']*100:>9.1f}% {row['lift']:>7.2f}x "
                  f"{row['recall']*100:>7.1f}% {row['lc_overlap']*100:>9.1f}% "
                  f"{det_imp:>+7.2f}% {lc_imp:>+7.2f}%")

    print(f"\n{'=' * 90}")
