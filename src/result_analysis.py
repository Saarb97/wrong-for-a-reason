import pandas as pd
from scipy.stats import mannwhitneyu
import numpy as np
import os
from sklearn.metrics import accuracy_score
import traceback
import time
from pathlib import Path
from scipy.stats import spearmanr
from tqdm import tqdm

# ---------------------------------------------------------------------------
# helper parameters
TARGET_N       = 1000
TOP_N_FEATURES = 20        # how many features to keep
K_EXEMPLARS    = 5         # rows per feature to save
# ---------------------------------------------------------------------------

def load_and_prepare_data(file_name):
    """Load CSV and drop metadata columns."""
    data = pd.read_csv(file_name)

    # Define the columns to drop before analysing results
    # Exluding the removal of text_col_name as it is needed down the pipeline for example samples
    columns_to_drop = [
        c for c in data.columns
        if c in ('cluster', 'named_entities', 'Unnamed: 0', 'pred', 'label', 'label_text', 'confidence', 'margin')
        or c.startswith('prob_')
    ]

    # Filter columns that exist in the data
    existing_columns_to_drop = [col for col in columns_to_drop if col in data.columns]
    data.drop(columns=existing_columns_to_drop, inplace=True)
    return data

def audit_feature_reliability(df, feature_cols, target_col, pred_col, out_path):
    """Compute feature reliability metrics: error rate when present, risk ratio, correlation."""
    records = []
    
    # Calculate Global Error Rate
    global_error = 1.0 - accuracy_score(df[target_col], df[pred_col])
    
    for feat in feature_cols:
        # 1. Binarize Feature (Assumption: NLI score > 0 is 'Present')
        # You can adjust this threshold or use the median
        mask_present = df[feat] > 0
        
        if mask_present.sum() < 10: # Skip rare features
            continue
            
        # 2. Calculate Error Rate when Feature is Present vs Absent
        # We look at the subset where the feature is active
        subset = df[mask_present]
        subset_error = 1.0 - accuracy_score(subset[target_col], subset[pred_col])
        
        # 3. Calculate "Risk Ratio" (How much more likely is failure?)
        # RR > 1.0 means the feature acts as a 'Risk Factor'
        risk_ratio = subset_error / (global_error + 1e-9)
        
        # 4. Correlation (Point-Biserial)
        # Does the continuous NLI score correlate with the binary Error status?
        # Error Status: 1 if prediction != true, else 0
        is_error = (df[target_col] != df[pred_col]).astype(int)
        corr, p_val = spearmanr(df[feat], is_error)
        
        records.append({
            "feature": feat,
            "prevalence": mask_present.mean(),
            "error_rate_when_present": subset_error,
            "global_error_rate": global_error,
            "risk_ratio": risk_ratio,
            "error_correlation_rho": corr,
            "p_value": p_val
        })
        
    res_df = pd.DataFrame(records).sort_values("risk_ratio", ascending=False)
    res_df.to_csv(out_path, index=False)
    
    # Print a summary for the logs
    valid_features = res_df[res_df['p_value'] < 0.05]
    print(f"\n[Reliability Audit] {len(valid_features)}/{len(feature_cols)} features show statistically significant correlation with Model Error.")
    print(f"Top Risk Factor: {res_df.iloc[0]['feature']} (Risk Ratio: {res_df.iloc[0]['risk_ratio']:.2f}x)")
    return res_df

# ---------------------------------------------------------------------------
# Strength (abs-median SHAP)  ← operates on the TN slice
# ---------------------------------------------------------------------------
def shap_importance(shap_tn, feature_names, top_n):
    # Median impact: Most negative values = strongest drivers of Class 0
    med_impact = np.median(shap_tn, axis=0)
    df = (pd.DataFrame({"Feature": feature_names,
                        "median_SHAP": med_impact})
            .query("median_SHAP < 0") # Focus on features pushing toward failure (Class 0)
            .sort_values("median_SHAP", ascending=True) # Lowest values first
            .head(top_n))
    return df


# ---------------------------------------------------------------------------
# Directionality of feature Value (“high” / “low”) pushing towards negative prediction
# ---------------------------------------------------------------------------
def add_directionality(imp_df, X_tn, shap_tn):
    dirs, rhos = [], []
    for feat in imp_df.Feature:
        j = X_tn.columns.get_loc(feat)
        xv, sv = X_tn[feat].values, shap_tn[:, j]
        rho, _ = spearmanr(xv, sv)
        
        # If rho is negative: Higher feature value -> More negative SHAP -> Failure
        dirs.append("high" if rho < 0 else "low")
        rhos.append(rho)
    
    imp_df["dir"] = dirs
    imp_df["rho"] = rhos
    return imp_df


# ---------------------------------------------------------------------------
# Exemplars (≤ k strongest TN rows per feature)
# ---------------------------------------------------------------------------
def extract_exemplars_pure_shap(df_tn, X_tn, shap_tn, imp_df, target_n=TARGET_N):
    exemplars, taken = {}, set()

    alloc = allocate_rows_by_mass(
        imp_df, 
        shap_tn, 
        X_tn, 
        target_n=target_n, 
        min_per_feat=1
    )

    for _, r in imp_df.iterrows():
        feat = r.Feature
        limit = alloc[feat]
        j = X_tn.columns.get_loc(feat)
        
        # Original SHAP values: Negative is Failure
        shap_vals = shap_tn[:, j]
        
        # We want the magnitude of the push towards FAILURE (Class 0)
        # 1. Zero out positive values (Safety drivers)
        # 2. Take absolute value of negative values (Failure drivers)
        scores = np.abs(np.minimum(shap_vals, 0))
        
        # Rows with 0 or positive SHAP are now 0; they will be at the bottom
        # Sort indices by score descending (highest failure impact first)
        order = np.argsort(-scores)
        
        chosen = []
        for idx in order:
            ridx = X_tn.index[idx]
            
            # Stop if we hit rows that don't push toward failure at all
            if scores[idx] <= 0:
                break
                
            if ridx in taken: 
                continue
                
            chosen.append(ridx)
            taken.add(ridx)
            
            if len(chosen) >= limit: 
                break

        if chosen:
            exemplars[feat] = (
                df_tn.loc[chosen].assign(
                    driver_feature=feat,
                    shap_val=shap_tn[np.isin(X_tn.index, chosen), j],
                    score=scores[np.isin(X_tn.index.values, chosen)]
                )
            )

    return exemplars

def extract_exemplars_shap_boundry_hybrid(
    df_tn, X_tn, shap_tn, imp_df, text_col, target_n=TARGET_N,
    min_abs_rho=0.05, prefer_consistent_sign=False, prob_col="prob_pos", beta=1.0
):
    exemplars, taken = {}, set()
    
    if "margin" in df_tn.columns:
        margins = pd.to_numeric(df_tn["margin"], errors="coerce").fillna(0).to_numpy()
    else:
        p = pd.to_numeric(df_tn.get(prob_col), errors="coerce")
        if p is None:
            margins = np.zeros(len(df_tn))
        else:
            if isinstance(p, pd.Series):
                margins = (p - 0.5).abs().to_numpy()
            else:
                p_arr = np.asarray(p)
                margins = np.abs(p_arr - 0.5)
                if margins.ndim == 0:
                    margins = np.full(len(df_tn), float(margins))  # broadcast scalar
                elif len(margins) != len(df_tn):
                    # align length defensively
                    raise ValueError(f"Length of p ({len(margins)}) != len(df_tn) ({len(df_tn)})")

    alloc = allocate_rows_by_mass(
        imp_df,
        shap_tn,
        X_tn,
        target_n=target_n,
        min_per_feat=1
    )
    print(f"Allocated {target_n} samples based on SHAP mass")
    for _, r in imp_df.iterrows():
        feat, d, rho = r.Feature, r.dir, r.rho
        consistency = None if (np.isnan(rho) or abs(rho) < min_abs_rho) else (d == "high")

        j = X_tn.columns.get_loc(feat)
        vals = X_tn[feat].values
        sh   = shap_tn[:, j]

        # base score = |SHAP| × boundary closeness
        score = _shap_boundary_score(sh, margins, beta=beta)

        # optional: enforce SHAP sign consistency with direction
        if prefer_consistent_sign and consistency is not None:
            mask = (sh < 0) 
            score = np.where(mask, score, -np.inf)

        order = np.argsort(-score)
        chosen = []
        for idx in order:
            ridx = X_tn.index[idx]
            if ridx in taken or not np.isfinite(score[idx]): continue
            chosen.append(ridx); taken.add(ridx)
            if len(chosen) >= alloc[feat]: break

        if chosen:
            exemplars[feat] = (
                df_tn.loc[chosen].assign(
                    driver_feature=feat,
                    shap_val=sh[np.isin(X_tn.index, chosen)],
                    score=score[np.isin(X_tn.index.values, chosen)]
                )
            )
    return exemplars



def finalize_exemplars_global(
    parts,                      # list of per-cluster DataFrames (each has text_col, shap_val, optional prob_pos, label)
    pool_pred,                  # full pool DF with [text_col, label, prob_pos]
    text_col, label_col,
    target_n: int,              # sample budget 
    seed: int = 42,
    target_pos_ratio: float | None = None
):
    if not parts:
        return pd.DataFrame(columns=[text_col, label_col])

    ex = pd.concat(parts, ignore_index=True)
    
    # Merge to get labels if not already present
    needed = [c for c in [label_col] if c not in ex.columns]
    if needed:
        ex = ex.merge(pool_pred[[text_col] + needed], on=text_col, how="left")

    # ---------------------------------------------------------
    # SORTING LOGIC: Determine the sorting metric
    # ---------------------------------------------------------
    if "score" in ex.columns:
        # Strategy II (Hybrid) uses 'score'
        sort_col = "score"
        ascending = False # Higher score = Better candidate
    elif "shap_val" in ex.columns:
        # Strategy I (Basic SHAP) uses raw shap values
        # We must sort by MAGNITUDE (absolute value)
        failure_only_shap = ex["shap_val"].clip(upper=0) 
        ex["__abs_shap"] = failure_only_shap.abs()
        sort_col = "__abs_shap"
        ascending = False
    else:
        # Fallback (should not happen given previous logic)
        raise ValueError("No 'score' or 'shap_val' found in exemplars.")

    # 1. Sort by the metric
    ex = ex.sort_values(sort_col, ascending=ascending)
    
    # 2. De-duplicate (keeping the highest scored instance)
    ex = ex.drop_duplicates(subset=[text_col], keep="first")

    # 3. Select Top N
    # We do NOT force class balance. We want the N 'hardest' samples.
    picked = ex.head(target_n)

    # ---------------------------------------------------------
    # DEFICIT CHECK
    # ---------------------------------------------------------
    if len(picked) < target_n:
        print(f"WARNING: Only found {len(picked)} valid SHAP exemplars (Target: {target_n}).")
    
    # Final shuffle to avoid order bias in training
    picked = picked.sample(frac=1, random_state=seed).reset_index(drop=True)
    
    return picked[[text_col, label_col]]


def _shap_boundary_score(shap_vals, margins, beta=1.0):
    # margin in [0, .5]; closeness ∈ [0,1]
    closeness = np.power(1.0 - np.minimum(margins, 0.5)/0.5, beta)
    # return np.abs(shap_vals) * closeness

    # Capture magnitude of negative SHAP, ignore positive (safety) pushes.
    failure_push = np.abs(np.minimum(shap_vals, 0)) 
    return failure_push * closeness


def allocate_rows_by_mass(imp_df, shap_tn, X_tn, target_n=TARGET_N, min_per_feat=1):
    """
    Allocates rows proportional to SHAP mass, but respects the maximum 'supply' 
    of available samples per feature to prevent wasted budget.
    """
    # 1. Map features to indices
    jmap = {f: X_tn.columns.get_loc(f) for f in imp_df.Feature}
    
    # 2. Calculate Mass (Demand) AND Available Count (Supply)
    mass = {}
    supply = {}
    
    for f in imp_df.Feature:
        col_idx = jmap[f]
        shap_vec = shap_tn[:, col_idx]

        # Look for negative values (failure drivers)
        neg_shap_magnitude = np.abs(np.minimum(shap_vec, 0))
        mass[f] = float(neg_shap_magnitude.sum())
        
        threshold = np.mean(np.abs(shap_vec)) + np.std(np.abs(shap_vec))
        threshold = np.maximum(threshold, 1e-3)
        # CHANGE: Supply is count of rows with significant negative impact
        supply[f] = (neg_shap_magnitude > threshold).sum()

    # 3. Iterative Allocation (Cap and Redistribute)
    allocated = {f: 0 for f in imp_df.Feature}
    remaining_budget = target_n
    
    # Features that can still accept more samples
    active_features = set(imp_df.Feature)
    
    while remaining_budget > 0 and active_features:
        # Calculate total mass of currently active features
        current_total_mass = sum(mass[f] for f in active_features)
        
        if current_total_mass == 0:
            break # Should not happen unless all remaining masses are 0
            
        # Distribute remaining budget proportionally
        step_allocation = {}
        for f in list(active_features):
            share = mass[f] / current_total_mass
            # Calculate fair share of the *remaining* budget
            target = allocated[f] + (share * remaining_budget)
            
            # Rounding can be tricky, we floor initially
            step_allocation[f] = int(target)
        
        # If budget is tight (less than 1 per feature), force distribute 1 by 1
        if sum(step_allocation.values()) <= sum(allocated.values()):
            # Fallback: Just fill one by one sorted by mass
            sorted_feats = sorted(active_features, key=lambda f: mass[f], reverse=True)
            for f in sorted_feats:
                if remaining_budget == 0: break
                if allocated[f] < supply[f]:
                    allocated[f] += 1
                    remaining_budget -= 1
            break

        # Apply Cap: Cannot exceed supply
        deltas = 0
        for f in list(active_features):
            # What we want to set it to
            target = step_allocation.get(f, allocated[f])
            
            # Enforce constraints
            final_val = min(target, supply[f])
            
            # Did we maximize this feature?
            if final_val >= supply[f]:
                active_features.remove(f) # Remove from pool, it's full
                final_val = supply[f]
            
            # Update
            diff = final_val - allocated[f]
            allocated[f] = final_val
            deltas += diff
        
        # Update remaining budget
        remaining_budget -= deltas
        
        # Safety break if no progress (avoid infinite loop)
        if deltas == 0:
            break

    # ---------------------------------------------------------
    # DEBUG REPORT
    # ---------------------------------------------------------
    total_mass = sum(mass.values()) or 1.0
    total_alloc = sum(allocated.values()) or 1
    
    print("\n--- Feature Allocation Report ---")
    print(f"{'Feature':<30} | {'Mass %':<8} | {'Alloc %':<8} | {'Count':<5} | {'Supply':<6}")
    print("-" * 75)
    
    # Sort by Allocated Count descending
    sorted_report = sorted(imp_df.Feature, key=lambda f: allocated[f], reverse=True)
    
    for f in sorted_report:
        mass_pct = (mass[f] / total_mass) * 100
        alloc_pct = (allocated[f] / total_alloc) * 100
        
        # Visual flag if massive discrepancy (Supply Capped)
        flag = "*" if (mass_pct - alloc_pct) > 5.0 else ""
        
        print(f"{f[:30]:<30} | {mass_pct:5.1f}%   | {alloc_pct:5.1f}%   | {allocated[f]:<5} | {supply[f]:<6} {flag}")
    
    print("-" * 75)
    print(f"Total Allocated: {total_alloc} / {target_n}\n")
    # ---------------------------------------------------------

    return allocated


def filter_statistically_valid_features(shap_matrix, y_pred, y_true, feature_names, alpha=0.05):
    # 1. Isolate groups
    tn_idx = np.where((y_pred == 0) & (y_true == 0))[0]
    fn_idx = np.where((y_pred == 0) & (y_true == 1))[0]
    
    # Safety: need enough samples to compare distributions
    if len(tn_idx) < 5 or len(fn_idx) < 5:
        return feature_names # Return all if we can't test

    valid_feats = []
    
    # 2. Test every feature
    for i, feat in enumerate(feature_names):
        tn_dist = shap_matrix[tn_idx, i]
        fn_dist = shap_matrix[fn_idx, i]
        
        try:
            _, p_val = mannwhitneyu(tn_dist, fn_dist, alternative='less')
            if p_val < alpha:
                valid_feats.append(feat)
        except ValueError:
            continue # Skip features with zero variance etc.
            
    return valid_feats


def analyse_results(
    results_folder_location: str,
    num_of_clusters: int,
    destination: str,
    text_col_name: str,
    target_col_name: str,
    suffix: str = "",
    target_n: int = TARGET_N,
    beta: float = 1.0,
    seed: int = 42
):

    oracle_y_true_col = "performance"
    # --- Setup Paths ---
    XGB_FOLDER = os.path.join(results_folder_location, 'xgboost_files')
    oof_preds_path = os.path.join(XGB_FOLDER, "oof_predictions.csv")
    
    os.makedirs(destination, exist_ok=True)

    # --- Load Global OOF Predictions (Matches reference) ---
    if not os.path.exists(oof_preds_path):
        raise FileNotFoundError(f"CRITICAL: OOF Predictions missing at {oof_preds_path}")
    
    global_oof = pd.read_csv(oof_preds_path)
    
    # Rename for clarity (Matches reference)
    rename_map = {"pred": "oracle_pred"}
    global_oof = global_oof.rename(columns=rename_map)

    successful, failed, errors = 0, 0, {}
    all_texts = []

    print(f"Starting sequential analysis of {num_of_clusters} clusters using OOF files")
    start_time = time.time()

    for i in tqdm(range(num_of_clusters), desc="Analyzing clusters", unit="cluster"):
        t0 = time.time()
        tqdm.write(f"Cluster {i} / {num_of_clusters} begun")

        try:
            # --- Define File Paths ---
            data_fp = os.path.join(results_folder_location, f'{i}_data.csv')
            shap_fp = os.path.join(XGB_FOLDER, f"{i}_oof_shap.csv")

            if not os.path.exists(data_fp):
                raise FileNotFoundError(f"Data file missing: {data_fp}")
            if not os.path.exists(shap_fp):
                tqdm.write(f"Cluster {i}: OOF SHAP file missing. Skipping.")
                errors[i] = "missing SHAP file"
                failed += 1
                continue

            # --- Load Data & SHAP (Matches reference) ---
            # using load_and_prepare_data as per original analyse_results request, 
            # but ensuring compatibility with reference merge logic
            # df = load_and_prepare_data(data_fp) 
            df = pd.read_csv(data_fp)  # Direct load to preserve all columns for merging
            shap_df = pd.read_csv(shap_fp)

            if text_col_name not in df.columns or oracle_y_true_col not in df.columns:
                print(f"Cluster {i}: Missing {text_col_name} or {oracle_y_true_col} columns in {data_fp}.")
                print(f'Columns found: {df.columns.tolist()}')
                errors[i] = "missing columns"
                failed += 1
                continue

            # --- Merge with OOF Predictions (Strictly matches reference) ---
            cluster_preds = global_oof[global_oof["cluster"] == i].copy()
            if cluster_preds.empty:
                errors[i] = "no OOF predictions"
                failed += 1
                continue
            
            # Merge logic from generate_basic_shap_exemplars:
            # Assuming df index aligns with row_id if row_id isn't a column, 
            # or strictly following the reference's left_index=True approach.
            merged = df.merge(cluster_preds[["row_id", "oracle_pred"]], left_index=True, right_on="row_id", how="inner")

            # Sanity checks post-merging
            if len(merged) != len(cluster_preds):
                tqdm.write(f"WARNING: Merge dropped rows! DF: {len(df)}, OOF: {len(cluster_preds)}, Merged: {len(merged)}")

            merged = merged.sort_values("row_id").reset_index(drop=True)

            # Sanity Check: Lengths must match SHAP
            if len(merged) != len(shap_df):
                tqdm.write(f"Cluster {i}: Mismatch - Data rows {len(merged)} vs SHAP rows {len(shap_df)}")
                errors[i] = "shape mismatch"
                failed += 1
                continue

            # --- Prepare Arrays for Analysis ---
            y = merged[oracle_y_true_col].astype(int)
            y_pred_cal = merged["oracle_pred"].astype(int)

            # Align features strictly to SHAP columns (Matches reference)
            feature_cols = shap_df.columns.tolist()
            
            # Ensure all SHAP features exist in data
            missing_feats = [f for f in feature_cols if f not in merged.columns]
            if missing_feats:
                tqdm.write(f"Cluster {i}: Missing features {missing_feats[:3]}...")
                errors[i] = "missing features"
                failed += 1
                continue

            X_use = merged[feature_cols] # Ensures column order matches SHAP
            shap_values_raw = shap_df.values
            
            # shap values were flipped in oof shap value gathering to focus on negative class. (base model failure)
            shap_signed = shap_values_raw 

            # --- True Negative (TN) Mask ---
            # Matches reference logic: looking for valid indices where pred==0 and actual==0
            tn_idx = np.where((y_pred_cal == 0) & (y.values == 0))[0]

            if not tn_idx.size:
                tqdm.write(f"Cluster {i} - no TN rows found; falling back to all true 0")
                tn_idx = np.where(y.values == 0)[0]
                if not tn_idx.size:
                    errors[i] = "no class-0 rows"
                    failed += 1
                    continue

            # Slice for TN analysis (Matches reference slicing)
            df_tn = merged.iloc[tn_idx].reset_index(drop=True)
            X_tn = merged.loc[merged.index[tn_idx], feature_cols].reset_index(drop=True)
            shap_tn = shap_signed[tn_idx]

            # ---- Ensure prob_pos is numeric (if it exists) ----
            if "prob_pos" in df_tn.columns:
                df_tn["prob_pos"] = pd.to_numeric(df_tn["prob_pos"], errors="coerce")

            # =================================================================
            # ORIGINAL ANALYSIS LOGIC RESTORED HERE
            # =================================================================

            # --- "Gate & Rank" Feature Selection ---
            # Step A: Get Raw Magnitude Rank
            raw_imp_df = shap_importance(shap_tn, feature_cols, TOP_N_FEATURES)
            
            # Step B: Apply Statistical Gate
            # We pass the full cluster data (shap_signed, y_pred_cal, y, cols) to compare TN vs FN
            valid_feats = filter_statistically_valid_features(
                shap_signed, y_pred_cal, y.values, feature_cols
            )
            
            # Step C: Intersect and Select Top N
            if valid_feats:
                imp_df = raw_imp_df[raw_imp_df['Feature'].isin(valid_feats)].head(TOP_N_FEATURES)
                tqdm.write(f"Cluster {i}: {len(valid_feats)} verified signals found. Top: {imp_df['Feature'].tolist()[:3]}")
            else:
                tqdm.write(f"Cluster {i}: No verified signals. Falling back to raw magnitude.")
                imp_df = raw_imp_df.head(TOP_N_FEATURES)

            if imp_df.empty:
                errors[i] = "empty SHAP table"
                failed += 1
                continue

            # Add directionality for consistency checks
            imp_df = add_directionality(imp_df, X_tn, shap_tn)
            imp_df.to_csv(os.path.join(destination, f'{i}_shap_direction.csv'), index=False)

            candidate_feats = imp_df['Feature'].tolist()
            
            # Run Audit
            full_audit_df = merged.copy()
            full_audit_df["pred"] = y_pred_cal
            full_audit_df["true"] = y
            audit_out_path = os.path.join(destination, f'{i}_feature_reliability.csv')
            audit_feature_reliability(full_audit_df, candidate_feats, "true", "pred", audit_out_path)

            # ---------- Exemplar Extraction (Hybrid Method) ----------------
            ex_rows = extract_exemplars_shap_boundry_hybrid(
                df_tn, X_tn, shap_tn, imp_df, text_col_name,
                target_n=target_n, min_abs_rho=0.05, prefer_consistent_sign=False,
                beta=beta
            )
            
            if len(ex_rows) == 0:
                raise Exception("No exemplar rows selected by 'extract_exemplars_shap_boundry_hybrid'")

            cluster_examples = []
            for feat, df_feat in ex_rows.items():
                df_feat = df_feat.copy()
                df_feat["driver_feature"] = feat
                cluster_examples.append(df_feat)

            if cluster_examples:
                ex_df = pd.concat(cluster_examples, ignore_index=True)
                cols = (["driver_feature", "shap_val"]
                        + [c for c in ex_df.columns if c not in ("driver_feature", "shap_val")])
                ex_df = ex_df[cols]
                ex_df.to_csv(os.path.join(destination, f"{i}_examples{suffix}.csv"), index=False)

            for df_feat in cluster_examples:
                all_texts.extend(df_feat[text_col_name].tolist())

            # ---------- Bookkeeping -----------------------------------------
            successful += 1
            tqdm.write(f"Cluster {i} finished in {time.time()-t0:.2f}s")

        except Exception as e:
            msg = f'Exception on cluster {i}: {e}\n{traceback.format_exc()}'
            tqdm.write(msg)
            errors[i] = str(e)
            failed += 1

    # ------- Finalize Exemplars Across Clusters ------------------------------
    pool_pred = pd.read_csv(os.path.join(Path(results_folder_location).parent, "pool_predictions.csv"))

    # Collect all successful files
    example_files = [pd.read_csv(os.path.join(destination, fi)) 
                     for fi in os.listdir(destination) if fi.endswith(f"_examples{suffix}.csv")]
    
    if not example_files:
        raise Exception("No exemplars were generated for any cluster.")

    final_df = finalize_exemplars_global(
        parts=example_files,
        pool_pred=pool_pred,
        text_col=text_col_name,
        label_col=target_col_name,
        target_n=target_n,
        seed=seed,
    )

    final_path = os.path.join(destination, f"all_clusters_examples{suffix}.csv")
    final_df.to_csv(final_path, index=False)
    print(f"Final exemplars: {len(final_df)} (target {target_n}) → {final_path}")

    # ------------- Summary ---------------------------------------------------
    elapsed = time.time() - start_time
    print(f"\nDone in {elapsed/60:.1f} min - {successful} ok · {failed} failed")
    if errors:
        print("\nError summary:")
        for idx, err in errors.items():
            print(f"  cluster {idx}: {str(err)[:120]}")

    return final_df


def generate_basic_shap_exemplars(
    results_folder_location: str,
    num_of_clusters: int,
    text_col_name: str,
    target_col_name: str,
    pool_pred: pd.DataFrame, 
    target_n: int,
    seed: int
) -> pd.DataFrame:
    
    oracle_y_true_col = "performance"
    xgboost_out_dir = os.path.join(results_folder_location, 'xgboost_files')
    oof_preds_path  = os.path.join(xgboost_out_dir, "oof_predictions.csv")
    
    if not os.path.exists(oof_preds_path):
        raise FileNotFoundError(f"CRITICAL: OOF Predictions missing at {oof_preds_path}")
        
    global_oof = pd.read_csv(oof_preds_path)
    
    # Rename for clarity
    rename_map = {"pred": "oracle_pred"} 
    global_oof = global_oof.rename(columns=rename_map)

    all_parts = []

    for i in range(num_of_clusters):
        try:
            data_fp = os.path.join(results_folder_location, f'{i}_data.csv')
            shap_fp = os.path.join(xgboost_out_dir, f"{i}_oof_shap.csv")

            if not os.path.exists(data_fp): raise FileNotFoundError(data_fp)
            if not os.path.exists(shap_fp): raise FileNotFoundError(shap_fp)
            
            df = pd.read_csv(data_fp)
            shap_df = pd.read_csv(shap_fp)
            
            cluster_preds = global_oof[global_oof["cluster"] == i].copy()
            if cluster_preds.empty: continue

            # MERGE
            merged = df.merge(cluster_preds[["row_id", "oracle_pred"]], left_index=True, right_on="row_id", how="inner")

            # Santity checks post-merging
            if len(merged) != len(cluster_preds):
                print(f"WARNING: Merge dropped rows! DF: {len(df)}, OOF: {len(cluster_preds)}, Merged: {len(merged)}")

            merged = merged.sort_values("row_id").reset_index(drop=True)
            
            if len(merged) != len(shap_df): raise ValueError(f"Shape Mismatch {i}")
            
            # FILTER: Base Failed + Oracle Predicted Failure
            mask = (merged["performance"] == 0) & (merged["oracle_pred"] == 0)
            valid_idx = np.where(mask)[0]

            if not valid_idx.size: continue

            # --- SLICE & SELECT ---
            df_tn = merged.iloc[valid_idx].reset_index(drop=True)
            
            # Align features strictly to SHAP columns
            feature_cols = shap_df.columns.tolist()
            X_tn = merged.loc[merged.index[valid_idx], feature_cols].reset_index(drop=True)
            shap_tn = shap_df.values[valid_idx]

            # Analysis
            imp_df = shap_importance(shap_tn, feature_cols, TOP_N_FEATURES)
            imp_df = add_directionality(imp_df, X_tn, shap_tn) # Now X_tn and shap_tn match perfectly
            if imp_df.empty: continue

            ex_rows = extract_exemplars_pure_shap(df_tn, X_tn, shap_tn, imp_df, target_n=target_n)
            
            cluster_examples = []
            for feat, df_feat in ex_rows.items():
                df_feat = df_feat.copy()
                df_feat["driver_feature"] = feat
                cluster_examples.append(df_feat)

            if cluster_examples:
                all_parts.append(pd.concat(cluster_examples, ignore_index=True))

        except Exception as e:
            print(f"Error in cluster {i}: {e}")
            raise e

    if not all_parts: raise RuntimeError("No exemplars found.")

    final_df = finalize_exemplars_global(
        parts=all_parts,
        pool_pred=pool_pred,
        text_col=text_col_name,
        label_col=target_col_name,
        target_n=target_n,
        seed=seed
    )

    return final_df