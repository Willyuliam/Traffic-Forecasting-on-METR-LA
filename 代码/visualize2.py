import os
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.spatial.distance import cdist
from DataProcess.dataset import load_data

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def load_config(config_path):
    with open(config_path, 'r') as f:
        return json.load(f)

def get_dataset_values(dataset, scaler):


    X = dataset.X.numpy() # [B, N, T]
    # 反归一化
    mean = scaler['mean_speed']
    std = scaler['std_speed']

    # 调整 mean/std shape 以便广播
    if mean.ndim == 1:
        mean = mean.reshape(1, -1, 1)
        std = std.reshape(1, -1, 1)

    X_original = X * std + mean
    return X_original.flatten()

def plot_distribution_comparison(train_vals, val_vals, test_vals, save_dir):
    """
    画 Train/Val/Test 三段的值分布（直方图 + KDE）
    """
    plt.figure(figsize=(12, 6))

    # 采样以加快绘图速度 (如果数据量太大)
    sample_size = 100000

    data_dict = {
        'Train': train_vals,
        'Val': val_vals,
        'Test': test_vals
    }

    for label, data in data_dict.items():
        if len(data) > sample_size:
            data_sample = np.random.choice(data, sample_size, replace=False)
        else:
            data_sample = data

        sns.histplot(data_sample, kde=True, stat="density", label=label, alpha=0.3, element="step")

    plt.title('Distribution Comparison (Train/Val/Test)')
    plt.xlabel('Traffic Value (Speed/Flow)')
    plt.ylabel('Density')
    plt.legend()
    plt.grid(True, alpha=0.3)

    save_path = os.path.join(save_dir, 'distribution_comparison.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved distribution plot to {save_path}")

def calculate_statistics(data, name):
    """
    计算统计量：均值、标准差、偏度、峰度、分位数
    """
    stats_dict = {
        'Dataset': name,
        'Mean': np.mean(data),
        'Std': np.std(data),
        'Skewness': stats.skew(data),
        'Kurtosis': stats.kurtosis(data),
        'P10': np.percentile(data, 10),
        'P50': np.percentile(data, 50),
        'P90': np.percentile(data, 90)
    }
    return stats_dict

def perform_distribution_tests(train_data, test_data):
    """
    执行分布检验：KS Test
    """
    # KS Test (Kolmogorov-Smirnov test)
    # 由于数据量巨大，KS test 几乎总是显著的。
    # 我们随机采样一部分进行检验
    sample_size = 5000
    train_sample = np.random.choice(train_data, min(len(train_data), sample_size), replace=False)
    test_sample = np.random.choice(test_data, min(len(test_data), sample_size), replace=False)

    ks_stat, ks_p = stats.ks_2samp(train_sample, test_sample)

    return {
        'KS_Statistic': ks_stat,
        'KS_P_Value': ks_p,
        'Significant': ks_p < 0.05
    }

def calculate_psi(expected, actual, buckets=10):
    """
    计算 PSI (Population Stability Index)
    """
    def scale_range(input, min, max):
        input += -(np.min(input))
        input /= np.max(input) / (max - min)
        input += min
        return input

    breakpoints = np.arange(0, buckets + 1) / (buckets) * 100
    breakpoints = np.percentile(expected, breakpoints)

    # Handle duplicate breakpoints
    breakpoints = np.unique(breakpoints)
    if len(breakpoints) < 2:
        return 0.0 # Cannot calculate PSI with insufficient unique values

    expected_percents = np.histogram(expected, breakpoints)[0] / len(expected)
    actual_percents = np.histogram(actual, breakpoints)[0] / len(actual)

    def sub_psi(e_perc, a_perc):
        if a_perc == 0:
            a_perc = 0.0001
        if e_perc == 0:
            e_perc = 0.0001

        value = (e_perc - a_perc) * np.log(e_perc / a_perc)
        return value

    psi_value = np.sum([sub_psi(expected_percents[i], actual_percents[i]) for i in range(len(expected_percents))])
    return psi_value

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config.json', help='Path to config file')
    parser.add_argument('--output_dir', default='visualization_results', help='Output directory')
    args = parser.parse_args()

    ensure_dir(args.output_dir)
    config = load_config(args.config)

    # Load Data
    dataset_path = config.get("dataset_path", "data/metr-la.h5")
    input_length = config["input_length"]
    output_length = config["output_length"]

    print("Loading data...")
    train_dataset, val_dataset, test_dataset, _, _, scaler = load_data(
        dataset_path,
        input_length,
        output_length,
        config.get("top_k", 5),
        adjacency_path=config.get("adjacency_path"),
        adjacency_norm=config.get("adjacency_norm", "sym"),
        adjacency_add_self_loops=config.get("adjacency_add_self_loops", False),
        diffusion_steps=config.get("diffusion_steps", 2),
        similarity_method=config.get("similarity_method", "mixed"),
        adaptive_threshold=config.get("adaptive_threshold", True),
        threshold_percentile=config.get("threshold_percentile", 80),
        temporal_weight=config.get("temporal_weight", True),
        region_cluster_count=config.get("region_cluster_count", 4),
        region_feature_period=config.get("region_feature_period"),
        region_internal_top_k=config.get("region_internal_top_k", 5),
        region_bridge_top_k=config.get("region_bridge_top_k", 2),
        region_min_size=config.get("region_min_size", 5)
    )

    print("Extracting values...")
    train_vals = get_dataset_values(train_dataset, scaler)
    val_vals = get_dataset_values(val_dataset, scaler)
    test_vals = get_dataset_values(test_dataset, scaler)

    # 1. Plot Distributions
    print("Plotting distributions...")
    plot_distribution_comparison(train_vals, val_vals, test_vals, args.output_dir)

    # 2. Calculate Statistics
    print("Calculating statistics...")
    stats_list = []
    stats_list.append(calculate_statistics(train_vals, 'Train'))
    stats_list.append(calculate_statistics(val_vals, 'Val'))
    stats_list.append(calculate_statistics(test_vals, 'Test'))

    stats_df = pd.DataFrame(stats_list)
    print("\nStatistics Summary:")
    print(stats_df.to_string(index=False))

    stats_csv_path = os.path.join(args.output_dir, 'distribution_statistics.csv')
    stats_df.to_csv(stats_csv_path, index=False)
    print(f"Saved statistics to {stats_csv_path}")

    # 3. Distribution Tests
    print("\nPerforming distribution tests (Train vs Test)...")
    ks_results = perform_distribution_tests(train_vals, test_vals)
    psi_value = calculate_psi(train_vals, test_vals)

    test_results = {
        'Test': ['KS Test', 'PSI'],
        'Statistic': [ks_results['KS_Statistic'], psi_value],
        'P-Value/Interpretation': [ks_results['KS_P_Value'], 'N/A'],
        'Significant/Drift': [ks_results['Significant'], psi_value > 0.1] # PSI > 0.1 usually indicates some drift
    }
    test_df = pd.DataFrame(test_results)
    print("\nDistribution Test Results:")
    print(test_df.to_string(index=False))

    test_csv_path = os.path.join(args.output_dir, 'distribution_tests.csv')
    test_df.to_csv(test_csv_path, index=False)

    # Generate Report Text
    report_path = os.path.join(args.output_dir, 'distribution_analysis_report.txt')
    with open(report_path, 'w') as f:
        f.write("Distribution Analysis Report\n")
        f.write("============================\n\n")

        f.write("1. Statistics Summary\n")
        f.write(stats_df.to_string(index=False))
        f.write("\n\n")

        f.write("2. Distribution Tests (Train vs Test)\n")
        f.write(test_df.to_string(index=False))
        f.write("\n\n")

        f.write("3. Analysis\n")
        if ks_results['Significant']:
            f.write("- KS Test indicates a significant difference between Train and Test distributions (p < 0.05).\n")
        else:
            f.write("- KS Test does not indicate a significant difference between Train and Test distributions.\n")

        if psi_value > 0.25:
            f.write(f"- PSI ({psi_value:.4f}) indicates SIGNIFICANT distribution drift (> 0.25).\n")
        elif psi_value > 0.1:
            f.write(f"- PSI ({psi_value:.4f}) indicates MODERATE distribution drift (> 0.1).\n")
        else:
            f.write(f"- PSI ({psi_value:.4f}) indicates INSIGNIFICANT distribution drift (< 0.1).\n")

        # Compare means
        train_mean = stats_df[stats_df['Dataset'] == 'Train']['Mean'].values[0]
        test_mean = stats_df[stats_df['Dataset'] == 'Test']['Mean'].values[0]
        train_std = stats_df[stats_df['Dataset'] == 'Train']['Std'].values[0]
        test_std = stats_df[stats_df['Dataset'] == 'Test']['Std'].values[0]

        if test_mean < train_mean:
            f.write(f"- Test set has lower mean value ({test_mean:.2f}) compared to Train set ({train_mean:.2f}).\n")
        else:
            f.write(f"- Test set has higher mean value ({test_mean:.2f}) compared to Train set ({train_mean:.2f}).\n")

        if test_std > train_std:
            f.write(f"- Test set has higher variance/std ({test_std:.2f}) compared to Train set ({train_std:.2f}).\n")
        else:
            f.write(f"- Test set has lower variance/std ({test_std:.2f}) compared to Train set ({train_std:.2f}).\n")

    print(f"Saved analysis report to {report_path}")

if __name__ == "__main__":
    main()

