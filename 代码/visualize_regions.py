"""
区域划分可视化脚本
展示节点embedding的降维投影和区域分布
"""
import os
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import torch

from DataProcess.dataset import load_data

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config.json', help='Path to config file')
    parser.add_argument('--output_dir', default='visualization_results', help='Output directory')
    return parser.parse_args()


def visualize_region_embeddings(node_embeddings, region_ids, region_stats, output_dir, method='both'):
    """
    可视化节点embedding的降维投影

    Args:
        node_embeddings: [N, D] 节点embedding
        region_ids: [N] 区域ID
        region_stats: 区域统计信息
        output_dir: 输出目录
        method: 'pca', 'tsne', or 'both'
    """
    os.makedirs(output_dir, exist_ok=True)

    # 转换为numpy
    if isinstance(node_embeddings, torch.Tensor):
        node_embeddings = node_embeddings.cpu().numpy()
    if isinstance(region_ids, (list, torch.Tensor)):
        region_ids = np.array(region_ids) if isinstance(region_ids, list) else region_ids.cpu().numpy()

    num_regions = len(region_stats)
    colors = plt.cm.tab10(np.linspace(0, 1, num_regions))

    # PCA降维
    if method in ['pca', 'both']:
        print("\n=== PCA降维可视化 ===")
        pca = PCA(n_components=2)
        embeddings_2d = pca.fit_transform(node_embeddings)

        plt.figure(figsize=(12, 10))
        for region_info in region_stats:
            region_id = region_info['region_id']
            mask = region_ids == region_id
            plt.scatter(embeddings_2d[mask, 0], embeddings_2d[mask, 1],
                       c=[colors[region_id]], label=f'Region {region_id} (n={region_info["num_nodes"]})',
                       alpha=0.7, s=100, edgecolors='black', linewidths=0.5)

        plt.xlabel(f'PC1 (explained var: {pca.explained_variance_ratio_[0]:.2%})')
        plt.ylabel(f'PC2 (explained var: {pca.explained_variance_ratio_[1]:.2%})')
        plt.title('Node Embeddings - PCA Projection (Region Clustering)')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        output_path = os.path.join(output_dir, 'region_embedding_pca.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ 保存PCA可视化: {output_path}")
        plt.close()

    # t-SNE降维
    if method in ['tsne', 'both']:
        print("\n=== t-SNE降维可视化 ===")
        tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(node_embeddings)-1))
        embeddings_2d = tsne.fit_transform(node_embeddings)

        plt.figure(figsize=(12, 10))
        for region_info in region_stats:
            region_id = region_info['region_id']
            mask = region_ids == region_id
            plt.scatter(embeddings_2d[mask, 0], embeddings_2d[mask, 1],
                       c=[colors[region_id]], label=f'Region {region_id} (n={region_info["num_nodes"]})',
                       alpha=0.7, s=100, edgecolors='black', linewidths=0.5)

        plt.xlabel('t-SNE Dimension 1')
        plt.ylabel('t-SNE Dimension 2')
        plt.title('Node Embeddings - t-SNE Projection (Region Clustering)')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        output_path = os.path.join(output_dir, 'region_embedding_tsne.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ 保存t-SNE可视化: {output_path}")
        plt.close()


def visualize_region_distribution(region_stats, output_dir):
    """可视化区域节点分布"""
    os.makedirs(output_dir, exist_ok=True)

    print("\n=== 区域节点分布 ===")
    region_ids = [stat['region_id'] for stat in region_stats]
    node_counts = [stat['num_nodes'] for stat in region_stats]

    plt.figure(figsize=(10, 6))
    bars = plt.bar(region_ids, node_counts, alpha=0.7, edgecolor='black')

    # 为每个bar添加不同颜色
    colors = plt.cm.tab10(np.linspace(0, 1, len(region_ids)))
    for bar, color in zip(bars, colors):
        bar.set_color(color)

    plt.xlabel('Region ID')
    plt.ylabel('Number of Nodes')
    plt.title('Node Distribution Across Regions')
    plt.grid(True, alpha=0.3, axis='y')

    # 在柱子上标注数值
    for i, (rid, count) in enumerate(zip(region_ids, node_counts)):
        plt.text(rid, count, str(count), ha='center', va='bottom', fontsize=10, fontweight='bold')

    plt.tight_layout()
    output_path = os.path.join(output_dir, 'region_node_distribution.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ 保存区域分布: {output_path}")
    plt.close()


def visualize_environment_distribution(env_labels, region_stats, time_slot_size, output_dir):
    """可视化区域×时间段环境分布"""
    os.makedirs(output_dir, exist_ok=True)

    print("\n=== 环境分布可视化 ===")

    num_regions = len(region_stats)
    num_timeslots = time_slot_size

    # 统计每个环境的样本数
    env_counts = {}
    for env_id in np.unique(env_labels):
        count = (env_labels == env_id).sum()
        env_counts[int(env_id)] = count

    # 创建热力图矩阵
    heatmap_data = np.zeros((num_regions, num_timeslots))
    for env_id, count in env_counts.items():
        region_id = env_id // num_timeslots
        timeslot_id = env_id % num_timeslots
        if region_id < num_regions and timeslot_id < num_timeslots:
            heatmap_data[region_id, timeslot_id] = count

    plt.figure(figsize=(14, 8))
    sns.heatmap(heatmap_data, annot=True, fmt='.0f', cmap='YlOrRd',
                xticklabels=[f'T{i}' for i in range(num_timeslots)],
                yticklabels=[f'R{i}' for i in range(num_regions)],
                cbar_kws={'label': 'Sample Count'})
    plt.xlabel('Time Slot')
    plt.ylabel('Region ID')
    plt.title(f'Environment Distribution (Region × Time Slot)\nTotal Environments: {num_regions * num_timeslots}')
    plt.tight_layout()

    output_path = os.path.join(output_dir, 'environment_distribution.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ 保存环境分布: {output_path}")
    plt.close()


def visualize_cross_region_connections(support_package, output_dir):
    """可视化跨区域连接"""
    os.makedirs(output_dir, exist_ok=True)

    print("\n=== 跨区域连接可视化 ===")

    descriptors = support_package['descriptors']
    all_supports = support_package['all']
    region_stats = support_package['region_stats']
    num_regions = len(region_stats)

    # 找到跨区域图
    cross_adj = None
    for desc, support in zip(descriptors, all_supports):
        if desc['scope'] == 'cross':
            cross_adj = support.numpy() if isinstance(support, torch.Tensor) else support
            break

    if cross_adj is None:
        print("⚠ 未找到跨区域图")
        return

    # 计算区域间连接强度
    region_ids = np.array(support_package['region_ids'])
    connection_matrix = np.zeros((num_regions, num_regions))

    for i in range(num_regions):
        for j in range(num_regions):
            if i != j:
                mask_i = region_ids == i
                mask_j = region_ids == j
                # 计算两个区域间的连接强度
                strength = cross_adj[np.ix_(mask_i, mask_j)].sum()
                connection_matrix[i, j] = strength

    plt.figure(figsize=(10, 8))
    sns.heatmap(connection_matrix, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=[f'R{i}' for i in range(num_regions)],
                yticklabels=[f'R{i}' for i in range(num_regions)],
                cbar_kws={'label': 'Connection Strength'})
    plt.xlabel('Target Region')
    plt.ylabel('Source Region')
    plt.title('Cross-Region Connection Strength Matrix')
    plt.tight_layout()

    output_path = os.path.join(output_dir, 'cross_region_connections.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ 保存跨区域连接: {output_path}")
    plt.close()


def main():
    args = parse_args()

    # 加载配置
    with open(args.config, 'r') as f:
        config = json.load(f)

    print("=" * 80)
    print("区域划分可视化")
    print("=" * 80)

    # 加载数据
    print("\n加载数据...")
    train_dataset, val_dataset, test_dataset, adj_tensor, support_package, scaler = load_data(
        config.get("dataset_path", "data/metr-la.h5"),
        config["input_length"],
        config["output_length"],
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
        region_feature_period=config.get("region_feature_period", 24),
        region_internal_top_k=config.get("region_internal_top_k", 5),
        region_bridge_top_k=config.get("region_bridge_top_k", 2),
        region_min_size=config.get("region_min_size", 5)
    )

    # 提取信息
    node_embeddings = support_package['node_embeddings']
    region_ids = support_package['region_ids']
    region_stats = support_package['region_stats']

    print(f"\n数据信息:")
    print(f"  节点数: {len(region_ids)}")
    print(f"  区域数: {len(region_stats)}")
    print(f"  环境数: {support_package['num_environments']}")
    print(f"  节点embedding维度: {node_embeddings.shape[1]}")

    # 1. 可视化节点embedding
    visualize_region_embeddings(node_embeddings, region_ids, region_stats,
                                args.output_dir, method='both')

    # 2. 可视化区域分布
    visualize_region_distribution(region_stats, args.output_dir)

    # 3. 可视化环境分布
    if 'env_labels' in support_package and 'train' in support_package['env_labels']:
        env_labels = support_package['env_labels']['train']
        time_slot_size = config.get("region_feature_period", 24)
        visualize_environment_distribution(env_labels, region_stats, time_slot_size, args.output_dir)

    # 4. 可视化跨区域连接
    visualize_cross_region_connections(support_package, args.output_dir)

    print("\n" + "=" * 80)
    print("✓ 可视化完成！")
    print(f"  输出目录: {args.output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()

