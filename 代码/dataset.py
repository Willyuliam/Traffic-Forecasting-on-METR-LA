import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import pickle
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

EPS = 1e-6

def _sym_norm(adj):
    deg = np.sum(adj, axis=-1)
    deg[deg <= EPS] = EPS
    deg_inv_sqrt = np.power(deg, -0.5)
    return deg_inv_sqrt[:, None] * adj * deg_inv_sqrt[None, :]

def _calculate_normalized_laplacian(adj):
    n = adj.shape[0]
    lap = np.eye(n) - _sym_norm(adj)
    return lap

def _calculate_random_walk_matrix(adj):
    deg = np.sum(adj, axis=-1)
    deg[deg <= EPS] = EPS
    return adj / deg[:, None]

def _calculate_reverse_random_walk_matrix(adj):
    return _calculate_random_walk_matrix(adj.T).T

def _build_diffusion_mats(adj, steps=2, include_self=True):
    mats = []
    rw = _calculate_random_walk_matrix(adj)
    rrw = _calculate_reverse_random_walk_matrix(adj)
    if include_self:
        mats.append(np.eye(adj.shape[0]))
    cur = np.eye(adj.shape[0])
    for _ in range(steps):
        cur = cur @ rw
        mats.append(cur.copy())
    cur = np.eye(adj.shape[0])
    for _ in range(steps):
        cur = cur @ rrw
        mats.append(cur.copy())
    return mats

def _load_adj_from_pickle(path):
    with open(path, 'rb') as f:
        adj_data = pickle.load(f, encoding='latin1')
    if isinstance(adj_data, dict):
        sensor_ids = adj_data.get('sensor_ids')
        distances = adj_data.get('distance')
        adj = adj_data.get('adj_mx') or adj_data.get('adjacency')
    elif isinstance(adj_data, (list, tuple)) and len(adj_data) >= 3:
        sensor_ids, distances, adj = adj_data[0], adj_data[1], adj_data[2]
    else:
        sensor_ids, distances, adj = None, None, adj_data
    adj = np.asarray(adj, dtype=np.float32)
    return sensor_ids, distances, adj

def _standardize(data, mean=None, std=None):
    if mean is None:
        mean = data.mean(axis=0)
    if std is None:
        std = data.std(axis=0)
    std[std < EPS] = 1.0
    return (data - mean) / std, mean, std

def _compute_enhanced_similarity(train_data, method='pearson', temporal_weight=True):
    """
    计算增强的节点相似度矩阵
    Args:
        train_data: 训练数据 [T, N]
        method: 相似度计算方法 ('pearson', 'spearman', 'dtw', 'mixed')
        temporal_weight: 是否对近期数据赋予更高权重
    Returns:
        相似度矩阵 [N, N]
    """
    N = train_data.shape[1]

    if temporal_weight:
        # 对近期数据赋予更高权重（指数衰减）
        T = train_data.shape[0]
        weights = np.exp(np.linspace(-2, 0, T))
        weights = weights / weights.sum()
        weighted_data = train_data * weights[:, None]
    else:
        weighted_data = train_data

    if method == 'pearson':
        # 皮尔逊相关系数
        corr = np.corrcoef(weighted_data.T)
    elif method == 'spearman':
        # 斯皮尔曼秩相关（对异常值更鲁棒）
        corr, _ = spearmanr(weighted_data, axis=0)
        if np.isnan(corr).any():
            corr = np.nan_to_num(corr, 0)
    elif method == 'cosine':
        # 余弦相似度
        normalized = weighted_data / (np.linalg.norm(weighted_data, axis=0, keepdims=True) + EPS)
        corr = np.dot(normalized.T, normalized) / weighted_data.shape[0]
    elif method == 'mixed':
        # 混合方法：结合多种相似度
        corr_p = np.corrcoef(weighted_data.T)
        corr_s, _ = spearmanr(weighted_data, axis=0)
        if np.isnan(corr_s).any():
            corr_s = np.nan_to_num(corr_s, 0)
        normalized = weighted_data / (np.linalg.norm(weighted_data, axis=0, keepdims=True) + EPS)
        corr_c = np.dot(normalized.T, normalized) / weighted_data.shape[0]
        # 加权组合
        corr = 0.5 * corr_p + 0.3 * corr_s + 0.2 * corr_c
    else:
        raise ValueError(f"Unknown similarity method: {method}")

    # 后处理
    np.fill_diagonal(corr, 0)  # 移除自环
    corr[corr < 0] = 0  # 只保留正相关

    return corr

def _build_adaptive_threshold_adj(similarity, adaptive_threshold=True, percentile=85):
    """
    基于自适应阈值构建邻接矩阵
    Args:
        similarity: 相似度矩阵
        adaptive_threshold: 是否使用自适应阈值
        percentile: 百分位数阈值
    Returns:
        邻接矩阵
    """
    N = similarity.shape[0]
    adj = np.zeros_like(similarity)

    if adaptive_threshold:
        # 对每个节点使用自适应阈值
        for i in range(N):
            valid_sim = similarity[i][similarity[i] > 0]
            if len(valid_sim) > 0:
                threshold = np.percentile(valid_sim, percentile)
                mask = similarity[i] >= threshold
                adj[i, mask] = similarity[i, mask]
    else:
        # 全局阈值
        threshold = np.percentile(similarity[similarity > 0], percentile)
        adj = similarity * (similarity >= threshold)

    # 确保对称性
    adj = np.maximum(adj, adj.T)

    return adj

def _build_sequences(values, hist_len, horizon):
    X, Y = [], []
    for t in range(0, values.shape[0] - hist_len - horizon + 1):
        X.append(values[t: t + hist_len])
        Y.append(values[t + hist_len: t + hist_len + horizon])
    X = np.array(X)
    Y = np.array(Y)
    return X, Y


def _compute_timeslot_labels(num_samples, time_slot_size=24):
    """计算每个样本的时间段标签"""
    return np.array([i % time_slot_size for i in range(num_samples)], dtype=np.int64)


def _compute_environment_labels(timeslot_labels, region_ids, num_nodes):
    """计算区域×时间段的环境标签

    Args:
        timeslot_labels: [num_samples] 时间段标签
        region_ids: [num_nodes] 区域ID
        num_nodes: 节点数量

    Returns:
        env_labels: [num_samples, num_nodes] 每个样本每个节点的环境ID
    """
    num_samples = len(timeslot_labels)
    num_regions = len(np.unique(region_ids))
    num_timeslots = len(np.unique(timeslot_labels))

    # 为每个节点计算环境标签：region_id * num_timeslots + timeslot_id
    env_labels = np.zeros((num_samples, num_nodes), dtype=np.int64)
    for i in range(num_samples):
        timeslot = timeslot_labels[i]
        for node_id in range(num_nodes):
            region_id = region_ids[node_id]
            env_labels[i, node_id] = region_id * num_timeslots + timeslot

    return env_labels


def _extract_region_cluster_features(train_data, seasonal_period=None):
    T, N = train_data.shape
    stats = [
        train_data.mean(axis=0),
        train_data.std(axis=0),
        np.percentile(train_data, 90, axis=0) - np.percentile(train_data, 10, axis=0),
    ]
    if seasonal_period and seasonal_period > 0 and T >= seasonal_period * 2:
        trimmed = train_data[: (T // seasonal_period) * seasonal_period]
        reshaped = trimmed.reshape(-1, seasonal_period, N)
        profile = reshaped.mean(axis=0)
        stats.append(profile.max(axis=0) - profile.min(axis=0))
        stats.append(profile.std(axis=0))
    features = np.stack(stats, axis=-1)
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    norm = np.linalg.norm(features, axis=-1, keepdims=True)
    norm[norm < EPS] = 1.0
    return features / norm


def _compress_labels(labels):
    unique = np.unique(labels)
    return unique.searchsorted(labels)


def _rebalance_clusters(labels, features, min_size):
    if min_size <= 1:
        return _compress_labels(labels)
    unique, counts = np.unique(labels, return_counts=True)
    while (counts < min_size).any() and len(unique) > 1:
        small_cluster = unique[np.argmin(counts)]
        small_idx = np.where(labels == small_cluster)[0]
        large_clusters = unique[unique != small_cluster]
        if large_clusters.size == 0:
            break
        centroids = np.stack([features[labels == lc].mean(axis=0) for lc in large_clusters])
        distances = cdist(features[small_idx], centroids)
        assignments = large_clusters[np.argmin(distances, axis=1)]
        labels[small_idx] = assignments
        unique, counts = np.unique(labels, return_counts=True)
    return _compress_labels(labels)


def _kmeans_cluster(features, cluster_count, min_size=1, max_iter=50, seed=42):
    N = features.shape[0]
    k = max(1, min(int(cluster_count), N))
    rng = np.random.default_rng(seed)
    centroids = features[rng.choice(N, size=k, replace=False)].copy()
    labels = np.zeros(N, dtype=np.int64)
    for _ in range(max_iter):
        distances = cdist(features, centroids)
        new_labels = distances.argmin(axis=1)
        if np.array_equal(new_labels, labels):
            labels = new_labels
            break
        labels = new_labels
        for idx in range(k):
            members = features[labels == idx]
            if len(members) == 0:
                centroids[idx] = features[rng.integers(0, N)]
            else:
                centroids[idx] = members.mean(axis=0)
    labels = _rebalance_clusters(labels, features, min_size)
    unique = np.unique(labels)
    centroids = np.stack([features[labels == u].mean(axis=0) for u in unique])
    return labels, centroids


def _mask_adjacency(adj, mask):
    mask_vec = mask.astype(np.float32)
    mask_mat = np.outer(mask_vec, mask_vec)
    masked = adj * mask_mat
    diag = np.zeros_like(adj)
    idx = np.arange(adj.shape[0])
    diag[idx, idx] = mask_vec
    return masked + diag


def _build_region_corr_adj(similarity, mask, top_k):
    node_idx = np.where(mask)[0]
    if node_idx.size <= 1 or top_k <= 0:
        return np.zeros_like(similarity)
    sub_sim = similarity[np.ix_(node_idx, node_idx)].copy()
    np.fill_diagonal(sub_sim, 0)
    k = min(top_k, sub_sim.shape[0] - 1)
    if k <= 0:
        return np.zeros_like(similarity)
    local = np.zeros_like(sub_sim)
    for i in range(sub_sim.shape[0]):
        row = sub_sim[i]
        if np.all(row <= 0):
            continue
        top_indices = np.argpartition(row, -k)[-k:]
        local[i, top_indices] = row[top_indices]
    local = np.maximum(local, local.T)
    full = np.zeros_like(similarity)
    full[np.ix_(node_idx, node_idx)] = local
    return _mask_adjacency(full, mask)


def _build_cross_region_adj(similarity, region_ids, top_k):
    if top_k <= 0:
        return np.zeros_like(similarity)
    N = similarity.shape[0]
    cross_adj = np.zeros_like(similarity)
    for i in range(N):
        mask = region_ids != region_ids[i]
        candidates = np.where(mask)[0]
        if candidates.size == 0:
            continue
        sims = similarity[i, candidates]
        if np.all(sims <= 0):
            continue
        k = min(top_k, candidates.size)
        top_indices = candidates[np.argpartition(sims, -k)[-k:]]
        cross_adj[i, top_indices] = similarity[i, top_indices]
    cross_adj = np.maximum(cross_adj, cross_adj.T)
    np.fill_diagonal(cross_adj, 0)
    return cross_adj


def _summarize_regions(region_ids):
    unique, counts = np.unique(region_ids, return_counts=True)
    return [{'region_id': int(uid), 'num_nodes': int(cnt)} for uid, cnt in zip(unique, counts)]


def load_data(filepath, input_length=12, output_length=12, top_k=5,
             adjacency_path=None, adjacency_norm="sym", adjacency_add_self_loops=True,
             diffusion_steps=2, similarity_method='mixed', adaptive_threshold=True,
             threshold_percentile=80, temporal_weight=True,
             region_cluster_count=4, region_feature_period=None,
             region_internal_top_k=5, region_bridge_top_k=2, region_min_size=5):
    df = pd.read_hdf(filepath)
    df = df.ffill().bfill()
    data = df.values.astype(np.float32)
    T = data.shape[0]
    train_end = int(T * 0.7)
    val_end = int(T * 0.8)
    train_data = data[:train_end]
    normed, mean, std = _standardize(data, train_data.mean(axis=0), train_data.std(axis=0))
    similarity = _compute_enhanced_similarity(
        train_data,
        method=similarity_method,
        temporal_weight=temporal_weight
    )
    corr_adj = _build_adaptive_threshold_adj(
        similarity,
        adaptive_threshold=adaptive_threshold,
        percentile=threshold_percentile
    )
    adj = None
    adj_path = adjacency_path or os.path.join(os.path.dirname(filepath), 'adj_mx.pkl')

    if adj_path and adj_path.endswith('.pkl') and os.path.exists(adj_path):
        sensor_ids, distances, adj = _load_adj_from_pickle(adj_path)
        print(f"✓ 使用预定义邻接矩阵: {adj_path}")
    elif adj_path and os.path.exists(adj_path):
        adj = np.load(adj_path)
        sensor_ids, distances = None, None
        print(f"✓ 使用预定义邻接矩阵: {adj_path}")
    else:
        print(f"⚠ 未找到预定义邻接矩阵，使用 {similarity_method} 相似度计算")
        K = max(1, min(top_k, similarity.shape[0]))
        adj_topk = np.zeros_like(similarity)
        for i in range(similarity.shape[0]):
            if similarity[i].max() > 0:
                neighbors = np.argpartition(similarity[i], -K)[-K:]
                adj_topk[i, neighbors] = similarity[i, neighbors]
        adj_topk = np.maximum(adj_topk, adj_topk.T)
        adj = np.maximum(adj_topk, corr_adj)
        sensor_ids, distances = None, None
        n_edges = (adj > 0).sum()
        avg_degree = n_edges / adj.shape[0]
        sparsity = 1 - n_edges / (adj.shape[0] ** 2)
        print(f"  - 节点数: {adj.shape[0]}")
        print(f"  - 边数: {n_edges}")
        print(f"  - 平均度: {avg_degree:.2f}")
        print(f"  - 稀疏度: {sparsity:.4f}")

    if adjacency_add_self_loops:
        np.fill_diagonal(adj, 1)
    if adjacency_norm == "row":
        deg = np.sum(adj, axis=1)
        deg[deg <= EPS] = EPS
        adj_norm = adj / deg[:, None]
    elif adjacency_norm == "none":
        adj_norm = adj
    else:
        adj_norm = _sym_norm(adj)

    region_features = _extract_region_cluster_features(train_data, seasonal_period=region_feature_period)
    region_ids, _ = _kmeans_cluster(region_features, region_cluster_count, min_size=region_min_size)
    region_masks = [region_ids == rid for rid in range(region_ids.max() + 1)]
    region_stats = _summarize_regions(region_ids)
    dist_msg = ', '.join(f"R{stat['region_id']}:{stat['num_nodes']}" for stat in region_stats)
    print(f"✓ 区域划分 K={len(region_stats)} ｜ {dist_msg}")

    def append_supports(storage, descriptors, mats, scope, graph_type, region_id=None):
        for order_idx, mat in enumerate(mats):
            storage.append(torch.tensor(mat, dtype=torch.float32))
            descriptors.append({
                'scope': scope,
                'graph_type': graph_type,
                'region_id': None if region_id is None else int(region_id),
                'order': int(order_idx)
            })

    support_tensors = []
    support_desc = []
    counters = {'global': 0, 'regional': 0, 'cross': 0}

    global_diffusions = _build_diffusion_mats(adj, steps=diffusion_steps)
    append_supports(support_tensors, support_desc, global_diffusions, 'global', 'topology')
    counters['global'] += len(global_diffusions)

    region_nodes = {}
    for region_id, mask in enumerate(region_masks):
        node_idx = np.where(mask)[0]
        region_nodes[int(region_id)] = node_idx.tolist()
        if node_idx.size <= 1:
            continue
        topo_adj = _mask_adjacency(adj, mask)
        topo_mats = _build_diffusion_mats(topo_adj, steps=diffusion_steps)
        append_supports(support_tensors, support_desc, topo_mats, 'regional', 'topology', region_id=region_id)
        counters['regional'] += len(topo_mats)
        corr_region_adj = _build_region_corr_adj(corr_adj, mask, max(1, region_internal_top_k))
        if np.any(corr_region_adj > 0):
            corr_mats = _build_diffusion_mats(corr_region_adj, steps=diffusion_steps)
            append_supports(support_tensors, support_desc, corr_mats, 'regional', 'correlation', region_id=region_id)
            counters['regional'] += len(corr_mats)

    cross_adj = _build_cross_region_adj(similarity, region_ids, region_bridge_top_k)
    if np.any(cross_adj > 0):
        cross_mats = _build_diffusion_mats(cross_adj, steps=diffusion_steps)
        append_supports(support_tensors, support_desc, cross_mats, 'cross', 'correlation')
        counters['cross'] += len(cross_mats)
    print(f"✓ 多图支持 ｜ 全局:{counters['global']} 区域:{counters['regional']} 跨区:{counters['cross']}")

    diffusion_tensors = support_tensors
    adj_tensor = torch.tensor(adj_norm, dtype=torch.float32)

    splits = {
        'train': normed[:train_end],
        'val': normed[train_end:val_end],
        'test': normed[val_end:]
    }
    split_offsets = {
        'train': 0,
        'val': train_end,
        'test': val_end
    }
    datasets = {}
    env_labels_all = {}
    for split, values in splits.items():
        X, Y = _build_sequences(values, input_length, output_length)
        num_samples = len(X)

        # 计算时间段标签（基于在整个数据集中的位置）
        start_offset = split_offsets[split]
        timeslot_labels = _compute_timeslot_labels(num_samples, time_slot_size=region_feature_period or 24)

        # 计算环境标签
        env_labels = _compute_environment_labels(timeslot_labels, region_ids, data.shape[1])
        env_labels_all[split] = env_labels

        dataset = TrafficDataset(X, Y, env_labels)
        datasets[split] = dataset
    scaler = {
        'mean_speed': mean,
        'std_speed': std,
        'sensor_ids': sensor_ids,
        'distances': distances
    }
    support_package = {
        'all': diffusion_tensors,
        'descriptors': support_desc,
        'region_ids': region_ids.tolist(),
        'region_stats': region_stats,
        'region_nodes': region_nodes,
        'region_assignments': torch.tensor(region_ids, dtype=torch.long),
        'node_embeddings': torch.tensor(region_features, dtype=torch.float32),
        'env_labels': env_labels_all,
        'num_environments': len(region_stats) * (region_feature_period or 24)
    }
    return (datasets['train'], datasets['val'], datasets['test'],
            adj_tensor, support_package, scaler)

class TrafficDataset(Dataset):
    def __init__(self, X, Y, env_labels=None):
        self.X = torch.tensor(X, dtype=torch.float32).permute(0, 2, 1)
        self.Y = torch.tensor(Y, dtype=torch.float32).permute(0, 2, 1)
        self.env_labels = torch.tensor(env_labels, dtype=torch.long) if env_labels is not None else None

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        if self.env_labels is not None:
            return self.X[idx], self.Y[idx], self.env_labels[idx]
        return self.X[idx], self.Y[idx]


class BalancedEnvironmentSampler(torch.utils.data.Sampler):
    """环境平衡采样器，确保batch中包含多样化的环境"""
    def __init__(self, env_labels, batch_size, num_samples_per_env=None):
        """
        Args:
            env_labels: [num_samples, num_nodes] 环境标签
            batch_size: batch大小
            num_samples_per_env: 每个环境采样的样本数，None则自动计算
        """
        self.env_labels = env_labels
        self.batch_size = batch_size
        self.num_samples = len(env_labels)

        # 统计每个环境的样本索引
        unique_envs = np.unique(env_labels)
        self.env_to_indices = {}
        for env_id in unique_envs:
            # 找到至少有一个节点属于该环境的样本
            mask = (env_labels == env_id).any(axis=1)
            self.env_to_indices[int(env_id)] = np.where(mask)[0].tolist()

        self.num_envs = len(self.env_to_indices)
        if num_samples_per_env is None:
            self.num_samples_per_env = max(1, batch_size // self.num_envs)
        else:
            self.num_samples_per_env = num_samples_per_env

    def __iter__(self):
        # 每个epoch打乱每个环境内的样本
        shuffled_env_indices = {}
        for env_id, indices in self.env_to_indices.items():
            shuffled = indices.copy()
            np.random.shuffle(shuffled)
            shuffled_env_indices[env_id] = shuffled

        # 生成batch
        batch_indices = []
        env_pointers = {env_id: 0 for env_id in self.env_to_indices.keys()}

        while len(batch_indices) < self.num_samples:
            current_batch = []
            for env_id in self.env_to_indices.keys():
                env_indices = shuffled_env_indices[env_id]
                pointer = env_pointers[env_id]

                # 循环采样
                for _ in range(self.num_samples_per_env):
                    if len(current_batch) >= self.batch_size:
                        break
                    current_batch.append(env_indices[pointer % len(env_indices)])
                    pointer += 1

                env_pointers[env_id] = pointer

                if len(current_batch) >= self.batch_size:
                    break

            batch_indices.extend(current_batch)

        return iter(batch_indices[:self.num_samples])

    def __len__(self):
        return self.num_samples


