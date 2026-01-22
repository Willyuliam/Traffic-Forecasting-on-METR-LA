import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class DiffusionGraphConv(nn.Module):
    def __init__(self, in_dim, out_dim, support_len, order, bias=True,
                 meta_bases=4, node_emb_dim=4, low_rank=8):
        super().__init__()
        self.support_len = support_len
        self.order = order
        self.low_rank = low_rank

        # 使用低秩分解：W = U @ V^T，大幅降低参数量
        in_features = in_dim * (support_len * order)
        self.meta_U = nn.Parameter(torch.randn(meta_bases, in_features, low_rank))
        self.meta_V = nn.Parameter(torch.randn(meta_bases, out_dim, low_rank))

        self.meta_proj = nn.Sequential(
            nn.Linear(node_emb_dim, meta_bases),
            nn.Softmax(dim=-1)
        )
        if bias:
            self.bias_bases = nn.Parameter(torch.zeros(meta_bases, out_dim))
        else:
            self.register_parameter('bias_bases', None)

    def forward(self, x, supports, node_emb):
        B, N, C = x.shape
        agg = []
        for support in supports:
            x1 = torch.einsum('nm,bmc->bnc', support, x)
            agg.append(x1)
            for _ in range(2, self.order + 1):
                x1 = torch.einsum('nm,bmc->bnc', support, x1)
                agg.append(x1)
        if not agg:
            raise RuntimeError('DiffusionGraphConv requires at least one support matrix')
        h = torch.cat(agg, dim=-1)  # [B, N, in_features]

        # 计算节点权重系数
        coeffs = self.meta_proj(node_emb)  # [N, K]

        # 低秩分解：对每个节点，组合K个低秩基
        # h @ (sum_k alpha_k * U_k @ V_k^T)
        U_combined = torch.einsum('nk,kir->nir', coeffs, self.meta_U)  # [N, in_features, rank]
        V_combined = torch.einsum('nk,kor->nor', coeffs, self.meta_V)  # [N, out_dim, rank]

        # 高效计算：(h @ U) @ V^T
        h_proj = torch.einsum('bnc,ncr->bnr', h, U_combined)  # [B, N, rank]
        out = torch.einsum('bnr,nor->bno', h_proj, V_combined)  # [B, N, out_dim]

        if self.bias_bases is not None:
            bias = torch.einsum('nk,kc->nc', coeffs, self.bias_bases)
            out = out + bias.unsqueeze(0)
        return out


class AdaptiveAdjacency(nn.Module):
    def __init__(self, num_nodes, rank):
        super().__init__()
        self.nodevec1 = nn.Parameter(torch.randn(num_nodes, rank))
        self.nodevec2 = nn.Parameter(torch.randn(rank, num_nodes))

    def forward(self):
        adj = F.relu(torch.mm(self.nodevec1, self.nodevec2))
        adj = F.softmax(adj, dim=-1)
        return adj


class TemporalBlock(nn.Module):
    def __init__(self, input_length, hidden_dim, layers, dropout,
                 meta_bases=4, node_emb_dim=4):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.layers = layers
        self.meta_bases = meta_bases
        self.expert_grus = nn.ModuleList([
            nn.GRU(input_size=1,
                   hidden_size=hidden_dim,
                   num_layers=layers,
                   batch_first=True,
                   dropout=dropout if layers > 1 else 0.0)
            for _ in range(meta_bases)
        ])
        self.meta_proj = nn.Linear(node_emb_dim, meta_bases)
        self.readout = nn.Linear(hidden_dim, input_length)

    def forward(self, x, node_emb):
        B, N, T = x.shape
        seq = x.view(B * N, T, 1)
        expert_feats = []
        for gru in self.expert_grus:
            h, _ = gru(seq)
            node_feat = h[:, -1]
            expert_feats.append(node_feat.view(B, N, -1))
        stacked = torch.stack(expert_feats, dim=-2)  # [B, N, K, H]
        alpha = torch.softmax(self.meta_proj(node_emb), dim=-1)  # [N, K]
        alpha = alpha.unsqueeze(0).unsqueeze(-1)
        combined = (stacked * alpha).sum(dim=-2)
        pred = self.readout(combined)
        return combined, pred


class CrossRegionAttention(nn.Module):
    """区域embedding驱动的跨区域attention"""
    def __init__(self, node_emb_dim, num_heads=4):
        super().__init__()
        self.num_heads = max(1, num_heads)
        self.head_dim = math.ceil(node_emb_dim / self.num_heads)
        self.embed_dim = self.head_dim * self.num_heads

        self.q_proj = nn.Linear(node_emb_dim, self.embed_dim)
        self.k_proj = nn.Linear(node_emb_dim, self.embed_dim)
        self.v_proj = nn.Linear(1, self.embed_dim)  # value从邻接矩阵权重
        self.out_proj = nn.Linear(self.embed_dim, 1)

    def forward(self, adj, node_emb, region_mask=None):
        """
        Args:
            adj: [N, N] 跨区域邻接矩阵
            node_emb: [N, D] 节点embedding
            region_mask: [N, N] 跨区域mask（可选）
        Returns:
            weighted_adj: [N, N] 加权后的邻接矩阵
        """
        N, _ = node_emb.shape

        # Multi-head attention
        Q = self.q_proj(node_emb).view(N, self.num_heads, self.head_dim)  # [N, H, d]
        K = self.k_proj(node_emb).view(N, self.num_heads, self.head_dim)  # [N, H, d]

        # 计算attention分数
        attn_scores = torch.einsum('ihd,jhd->hij', Q, K) / (self.head_dim ** 0.5)  # [H, N, N]

        if region_mask is not None:
            attn_scores = attn_scores.masked_fill(~region_mask.unsqueeze(0), float('-inf'))

        attn_weights = torch.softmax(attn_scores, dim=-1)  # [H, N, N]

        # 应用到邻接矩阵
        V = self.v_proj(adj.unsqueeze(-1))  # [N, N, embed_dim]
        V = V.view(N, N, self.num_heads, self.head_dim).permute(2, 0, 1, 3)  # [H, N, N, d]

        # 加权聚合
        out = torch.einsum('hij,hijd->hid', attn_weights, V)  # [H, N, d]
        out = out.permute(1, 0, 2).contiguous().view(N, self.embed_dim)  # [N, D]

        # 输出权重
        weights = torch.sigmoid(self.out_proj(out)).squeeze(-1)  # [N]

        # 广播到邻接矩阵
        weighted_adj = adj * weights.unsqueeze(1)
        return weighted_adj


class SpatialBranch(nn.Module):
    def __init__(self, num_nodes, in_dim, hidden_dim, output_length,
                 supports_len, order, layers, dropout,
                 node_emb_dim, meta_bases, low_rank=8,
                 use_glu=False, use_residual=False,
                 support_attention=True, edge_dropout=0.0,
                 cross_region_attention=True):
        super().__init__()
        self.layers = nn.ModuleList()
        self.use_glu = use_glu
        self.use_residual = use_residual
        self.support_attention = support_attention
        self.edge_dropout = edge_dropout
        self.cross_region_attention = cross_region_attention

        dim_in = in_dim
        for _ in range(layers):
            self.layers.append(
                DiffusionGraphConv(dim_in, hidden_dim, supports_len, order,
                                   meta_bases=meta_bases, node_emb_dim=node_emb_dim,
                                   low_rank=low_rank)
            )
            dim_in = hidden_dim
        if use_glu:
            self.gates = nn.ModuleList([
                nn.Linear(hidden_dim, hidden_dim) for _ in range(layers)
            ])
        else:
            self.gates = None
        self.dropout = nn.Dropout(dropout)
        self.readout = nn.Linear(dim_in, output_length)
        if support_attention:
            self.support_gate = nn.Linear(node_emb_dim, supports_len)
        if cross_region_attention:
            self.cross_attn = CrossRegionAttention(node_emb_dim)

    def _drop_edges(self, supports):
        if self.edge_dropout <= 0 or not self.training:
            return supports
        dropped = []
        for support in supports:
            mask = (torch.rand_like(support) > self.edge_dropout).float()
            dropped.append(support * mask)
        return dropped

    def forward(self, x, supports, node_emb, support_descriptors=None, region_assignments=None):
        supports = self._drop_edges(supports)

        # 应用跨区域attention
        if self.cross_region_attention and support_descriptors is not None and region_assignments is not None:
            processed_supports = []
            for idx, support in enumerate(supports):
                if idx < len(support_descriptors):
                    desc = support_descriptors[idx]
                    if desc.get('scope') == 'cross':
                        # 对跨区域图应用区域embedding驱动的attention
                        support = self.cross_attn(support, node_emb)
                processed_supports.append(support)
            supports = processed_supports

        # 全局support attention
        attn_weights = None
        if self.support_attention:
            attn = torch.softmax(self.support_gate(node_emb), dim=-1)
            attn_weights = attn.mean(dim=0)

        weighted_supports = []
        for idx, support in enumerate(supports):
            if attn_weights is not None and idx < attn_weights.size(0):
                weighted_supports.append(support * attn_weights[idx])
            else:
                weighted_supports.append(support)

        h = x
        for idx, layer in enumerate(self.layers):
            out = layer(h, weighted_supports, node_emb)
            if self.use_glu:
                gate = torch.sigmoid(self.gates[idx](out))
                out = out * gate
            out = F.relu(out)
            out = self.dropout(out)
            if self.use_residual and out.shape == h.shape:
                out = out + h
            h = out
        return self.readout(h)


class STModel(nn.Module):
    def __init__(self, num_nodes, input_length, output_length,
                 temporal_hidden=64, temporal_layers=2,
                 spatial_channels=32, spatial_layers=2,
                 diffusion_steps=2, dropout=0.1,
                 supports=None, use_adaptive_adj=True, adaptive_rank=8,
                 use_spatial_glu=False, use_spatial_residual=False,
                 meta_bases=4, node_emb_dim=4, low_rank=8,
                 edge_dropout=0.0, support_attention=True,
                 cross_region_attention=True):
        super().__init__()
        self.output_length = output_length
        support_tensors = []
        raw_emb = None
        region_assign = None
        support_descs = None

        if supports is not None:
            if isinstance(supports, dict):
                tensors = supports.get('all') or []
                support_tensors = tensors
                raw_emb = supports.get('node_embeddings')
                region_assign = supports.get('region_assignments')
                support_descs = supports.get('descriptors')
            else:
                support_tensors = supports

        self.support_descriptors = support_descs
        effective_dim = raw_emb.size(-1) if isinstance(raw_emb, torch.Tensor) else node_emb_dim
        self.node_emb_dim = effective_dim

        if isinstance(raw_emb, torch.Tensor):
            self.node_embeddings = nn.Parameter(raw_emb.clone())
        else:
            self.node_embeddings = nn.Parameter(torch.randn(num_nodes, effective_dim))

        if isinstance(region_assign, torch.Tensor):
            self.register_buffer('region_assignments', region_assign.long())
        else:
            self.region_assignments = None

        self.temporal_branch = TemporalBlock(input_length, temporal_hidden,
                                             temporal_layers, dropout,
                                             meta_bases=meta_bases,
                                             node_emb_dim=self.node_emb_dim)
        support_len = len(support_tensors)
        self.register_buffer('supports_tensor', torch.stack(support_tensors) if support_tensors else None)
        self.use_adaptive = use_adaptive_adj

        if use_adaptive_adj:
            self.adaptive_adj = AdaptiveAdjacency(num_nodes, adaptive_rank)
            support_len += 1

        self.spatial_branch = SpatialBranch(num_nodes,
                                            temporal_hidden,
                                            spatial_channels,
                                            output_length,
                                            support_len,
                                            diffusion_steps,
                                            spatial_layers,
                                            dropout,
                                            node_emb_dim=self.node_emb_dim,
                                            meta_bases=meta_bases,
                                            low_rank=low_rank,
                                            use_glu=use_spatial_glu,
                                            use_residual=use_spatial_residual,
                                            support_attention=support_attention,
                                            edge_dropout=edge_dropout,
                                            cross_region_attention=cross_region_attention)
        fusion_in = output_length + output_length
        self.fusion = nn.Sequential(
            nn.Linear(fusion_in, fusion_in // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_in // 2, output_length)
        )

    def _collect_supports(self):
        supports = []
        if self.supports_tensor is not None:
            supports.append(self.supports_tensor)
        if self.use_adaptive:
            adaptive = self.adaptive_adj().unsqueeze(0)
            supports.append(adaptive)
        if not supports:
            return None
        return torch.cat(supports, dim=0)

    def forward(self, x):
        if self.node_embeddings is None:
            raise RuntimeError("Node embeddings required for meta-parameter modules")
        temporal_features, temporal_seq = self.temporal_branch(x, self.node_embeddings)
        supports_tensor = self._collect_supports()
        supports = []
        if supports_tensor is not None:
            for support in supports_tensor:
                supports.append(support)
        if not supports:
            raise RuntimeError("No support matrices available for spatial branch")
        spatial_out = self.spatial_branch(temporal_features, supports, self.node_embeddings,
                                          self.support_descriptors, self.region_assignments)
        temporal_out = temporal_seq[..., :self.output_length]
        fused = torch.cat([temporal_out, spatial_out], dim=-1)
        return self.fusion(fused)

    def environment_loss(self, preds, targets, loss_fn, mode='variance', irm_lambda=0.0):
        if self.region_assignments is None:
            return torch.tensor(0.0, device=preds.device)
        region_ids = self.region_assignments
        unique = torch.unique(region_ids)
        env_losses = []
        for rid in unique:
            mask = region_ids == rid
            if mask.sum() == 0:
                continue
            env_pred = preds[:, mask]
            env_target = targets[:, mask]
            env_losses.append(loss_fn(env_pred, env_target))
        if not env_losses:
            return torch.tensor(0.0, device=preds.device)
        env_losses = torch.stack(env_losses)
        variance_penalty = env_losses.var()
        irm_penalty = torch.tensor(0.0, device=preds.device)
        if irm_lambda > 0:
            dummy = torch.tensor(1.0, device=preds.device, requires_grad=True)
            irm_losses = env_losses * dummy
            grad = torch.autograd.grad(irm_losses.sum(), dummy, create_graph=True)[0]
            irm_penalty = grad.pow(2)
        if mode == 'variance':
            return variance_penalty + irm_lambda * irm_penalty
        if mode == 'max':
            return (env_losses.max() - env_losses.min()) + irm_lambda * irm_penalty
        return variance_penalty + irm_lambda * irm_penalty

    def autoregressive_predict(self, x, horizon, teacher_forcing_ratio=1.0, targets=None):
        """Generate predictions step-by-step with optional scheduled sampling."""
        ratio = float(teacher_forcing_ratio)
        if 0.0 < ratio < 1.0 and targets is None:
            raise ValueError("targets required when teacher forcing ratio between 0 and 1")
        model_out = self.forward(x)
        preds = []
        prev_input = model_out[..., 0:1]
        for step in range(horizon):
            if step == 0:
                preds.append(model_out[..., step:step + 1])
                continue
            use_teacher = torch.rand(1, device=model_out.device).item() < ratio
            if use_teacher and targets is not None and step < targets.size(-1):
                prev_input = targets[..., step:step + 1]
            else:
                prev_input = model_out[..., step:step + 1] if step < model_out.size(-1) else prev_input
            preds.append(prev_input)
        return torch.cat(preds, dim=-1)
