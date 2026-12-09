import pandas as pd
from scipy.stats import mannwhitneyu
import os


def load_data(file_path):
    return pd.read_csv(file_path)


def group_data_by_cluster(data_df):
    return data_df.groupby('cluster')


def get_passed_prompts(data_df, textual_cols):
    # Keep only columns that actually exist in the DataFrame
    existing_cols = [col for col in textual_cols if col in data_df.columns]
    
    # If there aren't enough columns to use the second one, return empty DataFrame
    if len(existing_cols) < 2:
        return pd.DataFrame(columns=[col for col in data_df.columns if col not in existing_cols])
    
    # Filter rows where the second textual column is 1
    filtered_df = data_df[data_df[existing_cols[1]] == 1]
    
    # Drop the textual columns that exist
    return filtered_df.drop(existing_cols, axis=1)



def get_failed_prompts(data_df, textual_cols):
                            # Target column
    return data_df[data_df[textual_cols[1]] == 0].drop(textual_cols, axis=1)


def calculate_descriptive_stats(group, textual_cols):
    cluster_df = pd.DataFrame()
    cluster_df = cluster_df.assign(mean=group.drop(textual_cols, axis=1).mean(),
                                   median=group.drop(textual_cols, axis=1).median(),
                                   std=group.drop(textual_cols, axis=1).std(),
                                   min=group.drop(textual_cols, axis=1).min(),
                                   max=group.drop(textual_cols, axis=1).max())
    return cluster_df


def calculate_statistical_significance(group, passed_prompts,  textual_cols):
    u_stats = []
    p_vals = []
    for col in group.drop(textual_cols, axis=1).columns:
        try:
            u_stat, p_val = mannwhitneyu(group[col], passed_prompts[col], alternative='two-sided')
            u_stats.append(u_stat)
            p_vals.append(p_val)
        except Exception as e:
            print(f'Error calculating mannwhitneyu for column {col}: {e}')
            print(f'group col len: {len(group[col])}')
            print(f'passed prompts len: {len(passed_prompts[col])}')
            u_stat, p_val = None, None

    return u_stats, p_vals


def process_cluster(group, passed_prompts, textual_cols):
    cluster_df = calculate_descriptive_stats(group, textual_cols)
    u_stats, p_vals = calculate_statistical_significance(group, passed_prompts, textual_cols)
    cluster_df = cluster_df.assign(u_stat=u_stats, p_val=p_vals)
    return cluster_df

def dataframe_to_string(df):
    # Convert DataFrame to a string in the desired format
    df_string = f"pd.DataFrame({{{', '.join([f'{col}: {df[col].tolist()}' for col in df.columns])}}}, index={df.index.tolist()})"
    return df_string

def create_cluster_summary_csv(cluster_groups, output_file, textual_cols):
    cluster_summary = []

    for cluster, group_df in cluster_groups:
        # Select only the "text" column and reset index for line numbers
        cluster_text_df = group_df[[textual_cols[0]]].reset_index()
        # Convert the DataFrame to a string representation
        cluster_text_str = dataframe_to_string(cluster_text_df)
        # Append cluster number and DataFrame string to the summary list
        cluster_summary.append([cluster, cluster_text_str])

    # Create a summary DataFrame
    summary_df = pd.DataFrame(cluster_summary, columns=['cluster', 'dataframe'])
    # Write the summary DataFrame to a CSV file
    summary_df.to_csv(output_file, index=False)


def _created_statistics_tables(num_clusters, textual_cols, destination):
    for i in range(num_clusters):  # Loop from 0_data.csv to (num_clusters-1)_data.csv
        file_name = os.path.join(destination, f"{i}_data.csv")
        data_df = load_data(file_name)
        cluster_groups = group_data_by_cluster(data_df)
        passed_prompts = get_passed_prompts(data_df, textual_cols)
        cluster_dfs = {}

        for cluster, group in cluster_groups:
            cluster_dfs[cluster] = process_cluster(group, passed_prompts, textual_cols)
            cluster_file = os.path.join(destination, f"{cluster}_statistics.csv")
            cluster_dfs[cluster].to_csv(cluster_file, index=False)

        # for cluster, df in cluster_dfs.items():
        #     df.to_csv(f'{destination}\\{cluster}_statistics.csv')


def split_clusters_data(clusters_df, destination) -> int:
    cluster_groups = group_data_by_cluster(clusters_df)
    print(f"Amount of cluster files created: {len(cluster_groups)}")
    for cluster, group in cluster_groups:
        filename = os.path.join(destination, f"{cluster}_data.csv")
        group.to_csv(filename, index=False)

    return len(cluster_groups)

def create_summarized_tables(clusters_df, text_col_name, target_col_name,  destination, num_clusters):
    # Textual columns are emitted from statistical analysis of their contents.
    textual_cols = [text_col_name, target_col_name, 'cluster', "label_text"]
    _created_statistics_tables(num_clusters, textual_cols, destination)