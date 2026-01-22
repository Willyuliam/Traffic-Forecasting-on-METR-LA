"""
时空数据分布可视化分析
用于理解交通数据在时间和空间维度上的分布变化，特别是针对request 6.1中提到的空间异质性问题
"""
import os
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from DataProcess.dataset import load_data
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def load_raw_data(filepath):
    """加载原始数据"""
    df = pd.read_hdf(filepath)
    df = df.ffill().bfill()
    data = df.values.astype(np.float32)
    return data, df


def split_data_by_time(data, train_ratio=0.7, val_ratio=0.1):
    """按时间划分数据集"""
    T = data.shape[0]
    train_end = int(T * train_ratio)
    val_end = int(T * (train_ratio + val_ratio))

    return {
        'train': data[:train_end],
        'val': data[train_end:val_end],
        'test': data[val_end:]
    }


def compute_distribution_stats(data):
    """计算数据的分布统计量"""
    return {
        'mean': np.mean(data, axis=0),
        'std': np.std(data, axis=0),
        'median': np.median(data, axis=0),
        'q25': np.percentile(data, 25, axis=0),
        'q75': np.percentile(data, 75, axis=0),
        'min': np.min(data, axis=0),
        'max': np.max(data, axis=0),
        'skewness': stats.skew(data, axis=0),
        'kurtosis': stats.kurtosis(data, axis=0)
    }


def visualize_temporal_distribution_shift(data_splits, output_dir, num_nodes_to_show=5):
    """可视化时间分布偏移：训练集、验证集、测试集的分布差异"""
    print("\n=== 1. 时间分布偏移分析 ===")

    # 随机选择几个节点进行展示
    num_nodes = data_splits['train'].shape[1]
    selected_nodes = np.random.choice(num_nodes, size=min(num_nodes_to_show, num_nodes), replace=False)

    # 1.1 分布直方图对比
    fig, axes = plt.subplots(len(selected_nodes), 3, figsize=(15, 3*len(selected_nodes)))
    if len(selected_nodes) == 1:
        axes = axes.reshape(1, -1)

    for idx, node_id in enumerate(selected_nodes):
        for col, (split_name, split_data) in enumerate(data_splits.items()):
            ax = axes[idx, col]
            node_data = split_data[:, node_id]
            ax.hist(node_data, bins=50, alpha=0.7, edgecolor='black')
            ax.set_title(f'Node {node_id} - {split_name.capitalize()}')
            ax.set_xlabel('Traffic Flow')
            ax.set_ylabel('Frequency')
            ax.grid(True, alpha=0.3)

            # 添加统计信息
            mean_val = np.mean(node_data)
            std_val = np.std(node_data)
            ax.axvline(mean_val, color='red', linestyle='--', linewidth=2, label=f'Mean={mean_val:.2f}')
            ax.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'temporal_distribution_histograms.png'), dpi=300, bbox_inches='tight')
    print(f"✓ 保存: temporal_distribution_histograms.png")
    plt.close()

    # 1.2 KL散度分析：量化训练集和测试集的分布差异
    print("\n计算KL散度（训练集 vs 测试集）:")
    kl_divergences = []
    for node_id in range(num_nodes):
        train_data = data_splits['train'][:, node_id]
        test_data = data_splits['test'][:, node_id]

        # 使用直方图估计概率分布
        bins = np.linspace(min(train_data.min(), test_data.min()),
                          max(train_data.max(), test_data.max()), 50)
        train_hist, _ = np.histogram(train_data, bins=bins, density=True)
        test_hist, _ = np.histogram(test_data, bins=bins, density=True)

        # 平滑处理避免零值
        train_hist = train_hist + 1e-10
        test_hist = test_hist + 1e-10
        train_hist = train_hist / train_hist.sum()
        test_hist = test_hist / test_hist.sum()

        # 计算KL散度
        kl_div = np.sum(test_hist * np.log(test_hist / train_hist))
        kl_divergences.append(kl_div)

    kl_divergences = np.array(kl_divergences)
    print(f"  平均KL散度: {np.mean(kl_divergences):.4f}")
    print(f"  最大KL散度: {np.max(kl_divergences):.4f}")
    print(f"  最小KL散度: {np.min(kl_divergences):.4f}")

    # 可视化KL散度分布
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(range(len(kl_divergences)), kl_divergences, alpha=0.7)
    ax.set_xlabel('Node ID')
    ax.set_ylabel('KL Divergence (Test || Train)')
    ax.set_title('Distribution Shift Across Nodes (KL Divergence)')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'temporal_kl_divergence.png'), dpi=300, bbox_inches='tight')
    print(f"✓ 保存: temporal_kl_divergence.png")
    plt.close()

    # 1.3 时间演化趋势
    fig, axes = plt.subplots(len(selected_nodes), 1, figsize=(15, 3*len(selected_nodes)))
    if len(selected_nodes) == 1:
        axes = [axes]

    all_data = np.concatenate([data_splits['train'], data_splits['val'], data_splits['test']], axis=0)
    train_len = len(data_splits['train'])
    val_len = len(data_splits['val'])

    for idx, node_id in enumerate(selected_nodes):
        ax = axes[idx]
        ax.plot(all_data[:, node_id], alpha=0.7, linewidth=0.5)
        ax.axvline(train_len, color='red', linestyle='--', label='Train/Val Split')
        ax.axvline(train_len + val_len, color='orange', linestyle='--', label='Val/Test Split')
        ax.set_title(f'Node {node_id} - Temporal Evolution')
        ax.set_xlabel('Time Step')
        ax.set_ylabel('Traffic Flow')
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'temporal_evolution.png'), dpi=300, bbox_inches='tight')
    print(f"✓ 保存: temporal_evolution.png")
    plt.close()


def visualize_spatial_heterogeneity(data, region_ids, region_stats, output_dir):
    """可视化空间异质性：不同区域的分布差异"""
    print("\n=== 2. 空间异质性分析 ===")

    num_regions = len(region_stats)
    print(f"区域数量: {num_regions}")

    # 2.1 不同区域的统计特征对比
    region_means = []
    region_stds = []
    region_ranges = []

    for region_info in region_stats:
        region_id = region_info['region_id']
        mask = np.array(region_ids) == region_id
        region_data = data[:, mask]

        region_means.append(np.mean(region_data))
        region_stds.append(np.std(region_data))
        region_ranges.append(np.max(region_data) - np.min(region_data))

    # 绘制区域统计特征
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].bar(range(num_regions), region_means, alpha=0.7, color='skyblue')
    axes[0].set_xlabel('Region ID')
    axes[0].set_ylabel('Mean Traffic Flow')
    axes[0].set_title('Mean Traffic Flow by Region')
    axes[0].grid(True, alpha=0.3)

    axes[1].bar(range(num_regions), region_stds, alpha=0.7, color='lightcoral')
    axes[1].set_xlabel('Region ID')
    axes[1].set_ylabel('Std Traffic Flow')
    axes[1].set_title('Standard Deviation by Region')
    axes[1].grid(True, alpha=0.3)

    axes[2].bar(range(num_regions), region_ranges, alpha=0.7, color='lightgreen')
    axes[2].set_xlabel('Region ID')
    axes[2].set_ylabel('Range')
    axes[2].set_title('Traffic Flow Range by Region')
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'spatial_region_statistics.png'), dpi=300, bbox_inches='tight')
    print(f"✓ 保存: spatial_region_statistics.png")
    plt.close()

    # 2.2 区域分布直方图对比
    fig, axes = plt.subplots(2, (num_regions + 1) // 2, figsize=(15, 8))
    axes = axes.flatten()

    for region_info in region_stats:
        region_id = region_info['region_id']
        mask = np.array(region_ids) == region_id
        region_data = data[:, mask].flatten()

        ax = axes[region_id]
        ax.hist(region_data, bins=50, alpha=0.7, edgecolor='black', color=f'C{region_id}')
        ax.set_title(f'Region {region_id} (n={region_info["num_nodes"]})')
        ax.set_xlabel('Traffic Flow')
        ax.set_ylabel('Frequency')
        ax.grid(True, alpha=0.3)

        # 添加统计信息
        mean_val = np.mean(region_data)
        ax.axvline(mean_val, color='red', linestyle='--', linewidth=2, label=f'Mean={mean_val:.2f}')
        ax.legend()

    # 隐藏多余的子图
    for idx in range(num_regions, len(axes)):
        axes[idx].axis('off')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'spatial_region_distributions.png'), dpi=300, bbox_inches='tight')
    print(f"✓ 保存: spatial_region_distributions.png")
    plt.close()

    # 2.3 区域间相似性热力图
    print("\n计算区域间的分布相似性:")
    similarity_matrix = np.zeros((num_regions, num_regions))

    for i, region_info_i in enumerate(region_stats):
        mask_i = np.array(region_ids) == region_info_i['region_id']
        data_i = data[:, mask_i].mean(axis=1)  # 区域平均

        for j, region_info_j in enumerate(region_stats):
            mask_j = np.array(region_ids) == region_info_j['region_id']
            data_j = data[:, mask_j].mean(axis=1)

            # 计算皮尔逊相关系数
            corr = np.corrcoef(data_i, data_j)[0, 1]
            similarity_matrix[i, j] = corr

    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(similarity_matrix, annot=True, fmt='.3f', cmap='coolwarm',
                xticklabels=[f'R{i}' for i in range(num_regions)],
                yticklabels=[f'R{i}' for i in range(num_regions)],
                vmin=-1, vmax=1, center=0, ax=ax)
    ax.set_title('Inter-Region Correlation Matrix')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'spatial_region_similarity.png'), dpi=300, bbox_inches='tight')
    print(f"✓ 保存: spatial_region_similarity.png")
    plt.close()

    # 打印相似性统计
    off_diag = similarity_matrix[~np.eye(num_regions, dtype=bool)]
    print(f"  区域间平均相关性: {np.mean(off_diag):.4f}")
    print(f"  区域间最大相关性: {np.max(off_diag):.4f}")
    print(f"  区域间最小相关性: {np.min(off_diag):.4f}")


def visualize_spatiotemporal_patterns(data, region_ids, region_stats, output_dir, period=24):
    """可视化时空模式：日周期性和区域差异"""
    print("\n=== 3. 时空模式分析 ===")

    num_regions = len(region_stats)
    T = data.shape[0]

    # 3.1 每个区域的日周期模式
    if T >= period * 2:
        trimmed = data[:(T // period) * period]
        reshaped = trimmed.reshape(-1, period, data.shape[1])

        fig, axes = plt.subplots(num_regions, 1, figsize=(12, 3*num_regions))
        if num_regions == 1:
            axes = [axes]

        for region_info in region_stats:
            region_id = region_info['region_id']
            mask = np.array(region_ids) == region_id

            # 计算区域的平均日周期
            region_daily = reshaped[:, :, mask].mean(axis=2).mean(axis=0)
            region_daily_std = reshaped[:, :, mask].mean(axis=2).std(axis=0)

            ax = axes[region_id]
            ax.plot(range(period), region_daily, linewidth=2, label=f'Region {region_id}')
            ax.fill_between(range(period),
                           region_daily - region_daily_std,
                           region_daily + region_daily_std,
                           alpha=0.3)
            ax.set_title(f'Region {region_id} - Daily Pattern (Nodes: {region_info["num_nodes"]})')
            ax.set_xlabel('Hour of Day' if period == 24 else 'Time Step in Period')
            ax.set_ylabel('Average Traffic Flow')
            ax.legend()
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'spatiotemporal_daily_patterns.png'), dpi=300, bbox_inches='tight')
        print(f"✓ 保存: spatiotemporal_daily_patterns.png")
        plt.close()

        # 3.2 所有区域的日周期对比
        fig, ax = plt.subplots(figsize=(12, 6))

        for region_info in region_stats:
            region_id = region_info['region_id']
            mask = np.array(region_ids) == region_id
            region_daily = reshaped[:, :, mask].mean(axis=2).mean(axis=0)
            ax.plot(range(period), region_daily, linewidth=2, label=f'Region {region_id}', marker='o')

        ax.set_title('Daily Patterns Across All Regions')
        ax.set_xlabel('Hour of Day' if period == 24 else 'Time Step in Period')
        ax.set_ylabel('Average Traffic Flow')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'spatiotemporal_daily_comparison.png'), dpi=300, bbox_inches='tight')
        print(f"✓ 保存: spatiotemporal_daily_comparison.png")
        plt.close()


def visualize_node_clustering(data, region_ids, output_dir, max_nodes=50):
    """可视化节点聚类结果"""
    print("\n=== 4. 节点聚类可视化 ===")

    num_nodes = min(data.shape[1], max_nodes)
    data_subset = data[:, :num_nodes]
    region_subset = np.array(region_ids)[:num_nodes]

    # 4.1 热力图展示节点时间序列和聚类结果
    fig, ax = plt.subplots(figsize=(15, 8))

    # 按区域排序
    sorted_indices = np.argsort(region_subset)
    sorted_data = data_subset[:, sorted_indices]
    sorted_regions = region_subset[sorted_indices]

    # 归一化以便可视化
    normalized_data = (sorted_data - sorted_data.min()) / (sorted_data.max() - sorted_data.min() + 1e-8)

    im = ax.imshow(normalized_data.T, aspect='auto', cmap='YlOrRd', interpolation='nearest')
    ax.set_xlabel('Time Step')
    ax.set_ylabel('Node ID (sorted by region)')
    ax.set_title('Spatiotemporal Heatmap (Nodes Grouped by Region)')

    # 添加区域分界线
    region_boundaries = []
    current_region = sorted_regions[0]
    for i, region in enumerate(sorted_regions):
        if region != current_region:
            region_boundaries.append(i)
            current_region = region

    for boundary in region_boundaries:
        ax.axhline(boundary - 0.5, color='blue', linewidth=2, linestyle='--')

    plt.colorbar(im, ax=ax, label='Normalized Traffic Flow')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'clustering_heatmap.png'), dpi=300, bbox_inches='tight')
    print(f"✓ 保存: clustering_heatmap.png")
    plt.close()


def generate_summary_report(data_splits, region_stats, kl_divergences, output_dir):
    """生成分析总结报告"""
    print("\n=== 5. 生成分析报告 ===")

    report = []
    report.append("=" * 80)
    report.append("时空数据分布分析报告")
    report.append("=" * 80)
    report.append("")

    # 数据集基本信息
    report.append("## 1. 数据集基本信息")
    report.append(f"训练集样本数: {data_splits['train'].shape[0]}")
    report.append(f"验证集样本数: {data_splits['val'].shape[0]}")
    report.append(f"测试集样本数: {data_splits['test'].shape[0]}")
    report.append(f"节点数量: {data_splits['train'].shape[1]}")
    report.append("")

    # 时间分布偏移
    report.append("## 2. 时间分布偏移分析")
    report.append(f"平均KL散度 (训练集 vs 测试集): {np.mean(kl_divergences):.4f}")
    report.append(f"KL散度标准差: {np.std(kl_divergences):.4f}")
    report.append("解读: KL散度越大，说明训练集和测试集的分布差异越大，")
    report.append("      这可能导致模型在测试集上的泛化性能下降。")
    report.append("")

    # 空间异质性
    report.append("## 3. 空间异质性分析")
    report.append(f"区域数量: {len(region_stats)}")
    report.append("各区域节点数量:")
    for stat in region_stats:
        report.append(f"  - 区域 {stat['region_id']}: {stat['num_nodes']} 个节点")
    report.append("")
    report.append("解读: 不同区域表现出不同的交通流量分布特征，")
    report.append("      这种空间异质性需要模型能够自适应地学习不同区域的特征。")
    report.append("")

    # 统计特征对比
    report.append("## 4. 各数据集统计特征对比")
    for split_name, split_data in data_splits.items():
        stats = compute_distribution_stats(split_data)
        report.append(f"\n{split_name.upper()} 集:")
        report.append(f"  全局平均值: {np.mean(stats['mean']):.4f}")
        report.append(f"  全局标准差: {np.mean(stats['std']):.4f}")
        report.append(f"  全局偏度: {np.mean(stats['skewness']):.4f}")
        report.append(f"  全局峰度: {np.mean(stats['kurtosis']):.4f}")
    report.append("")

    # 建议
    report.append("## 5. 模型设计建议")
    report.append("基于以上分析，针对时空分布偏移和空间异质性问题，建议:")
    report.append("1. 使用区域自适应机制，为不同区域学习不同的参数")
    report.append("2. 引入域自适应或迁移学习技术，减少训练集和测试集的分布差异")
    report.append("3. 使用元学习方法，使模型能够快速适应不同的分布")
    report.append("4. 考虑使用对抗训练或分布对齐技术增强模型鲁棒性")
    report.append("")
    report.append("=" * 80)

    # 保存报告
    report_path = os.path.join(output_dir, 'analysis_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report))

    print(f"✓ 保存: analysis_report.txt")
    print("\n报告内容:")
    print('\n'.join(report))


def main():
    parser = argparse.ArgumentParser(description='时空数据分布可视化分析')
    parser.add_argument('--config', default='config.json', help='配置文件路径')
    parser.add_argument('--data', help='数据集路径覆盖')
    parser.add_argument('--output', default='visualization_results', help='输出目录')
    parser.add_argument('--nodes_show', type=int, default=5, help='展示的节点数量')
    parser.add_argument('--period', type=int, default=24, help='周期长度（用于日周期分析）')
    args = parser.parse_args()

    # 加载配置
    with open(args.config, 'r') as f:
        config = json.load(f)

    dataset_path = args.data or config.get("dataset_path", "data/metr-la.h5")
    output_dir = args.output
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 80)
    print("时空数据分布可视化分析")
    print("=" * 80)
    print(f"数据集: {dataset_path}")
    print(f"输出目录: {output_dir}")
    print("=" * 80)

    # 加载原始数据
    print("\n加载数据...")
    raw_data, df = load_raw_data(dataset_path)
    print(f"✓ 数据形状: {raw_data.shape} (时间步, 节点数)")

    # 加载处理后的数据和区域信息
    print("\n加载数据和区域划分信息...")
    _, _, _, _, support_package, _ = load_data(
        dataset_path,
        config["input_length"],
        config["output_length"],
        config.get("top_k", 5),
        adjacency_path=config.get("adjacency_path"),
        region_cluster_count=config.get("region_cluster_count", 4),
        region_feature_period=config.get("region_feature_period"),
        region_internal_top_k=config.get("region_internal_top_k", 5),
        region_bridge_top_k=config.get("region_bridge_top_k", 2),
        region_min_size=config.get("region_min_size", 5)
    )

    region_ids = support_package['region_ids']
    region_stats = support_package['region_stats']

    # 划分数据集
    data_splits = split_data_by_time(raw_data)

    # 计算KL散度（用于后续报告）
    num_nodes = raw_data.shape[1]
    kl_divergences = []
    for node_id in range(num_nodes):
        train_data = data_splits['train'][:, node_id]
        test_data = data_splits['test'][:, node_id]
        bins = np.linspace(min(train_data.min(), test_data.min()),
                          max(train_data.max(), test_data.max()), 50)
        train_hist, _ = np.histogram(train_data, bins=bins, density=True)
        test_hist, _ = np.histogram(test_data, bins=bins, density=True)
        train_hist = train_hist + 1e-10
        test_hist = test_hist + 1e-10
        train_hist = train_hist / train_hist.sum()
        test_hist = test_hist / test_hist.sum()
        kl_div = np.sum(test_hist * np.log(test_hist / train_hist))
        kl_divergences.append(kl_div)
    kl_divergences = np.array(kl_divergences)

    # 执行可视化分析
    visualize_temporal_distribution_shift(data_splits, output_dir, args.nodes_show)
    visualize_spatial_heterogeneity(data_splits['train'], region_ids, region_stats, output_dir)
    visualize_spatiotemporal_patterns(data_splits['train'], region_ids, region_stats, output_dir, args.period)
    visualize_node_clustering(data_splits['train'], region_ids, output_dir)
    generate_summary_report(data_splits, region_stats, kl_divergences, output_dir)

    print("\n" + "=" * 80)
    print("✓ 所有可视化分析完成！")
    print(f"✓ 结果保存在: {output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()

