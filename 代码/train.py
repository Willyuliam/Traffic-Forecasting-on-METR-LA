import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json
import argparse
import random
import numpy as np
import torch
import torch.nn as nn

from DataProcess.dataset import load_data, BalancedEnvironmentSampler
from model.st_model import STModel


def masked_mse_np(preds, labels, null_val=np.nan):

    with np.errstate(divide='ignore', invalid='ignore'):
        if np.isnan(null_val):
            mask = ~np.isnan(labels)
        else:
            mask = np.not_equal(labels, null_val)
        mask = mask.astype('float32')
        mask /= np.mean(mask)
        loss = np.square(np.subtract(preds, labels)).astype('float32')
        loss = np.nan_to_num(loss * mask)
        return np.mean(loss)


def masked_mae_np(preds, labels, null_val=np.nan):

    with np.errstate(divide='ignore', invalid='ignore'):
        if np.isnan(null_val):
            mask = ~np.isnan(labels)
        else:
            mask = np.not_equal(labels, null_val)
        mask = mask.astype('float32')
        mask /= np.mean(mask)
        loss = np.abs(np.subtract(preds, labels)).astype('float32')
        loss = np.nan_to_num(loss * mask)
        return np.mean(loss)


def masked_mape_np(preds, labels, null_val=np.nan, eps=1e-3):
    """
    带掩码的平均绝对百分比误差（MAPE），增加了对接近零的真实值的处理。
    """
    with np.errstate(divide='ignore', invalid='ignore'):
        if np.isnan(null_val):
            mask = ~np.isnan(labels)
        else:
            mask = np.not_equal(labels, null_val)

        # 额外掩码：排除那些真实值绝对值小于 eps 的位置
        mask = mask & (np.abs(labels) >= eps)

        mask = mask.astype('float32')
        if np.mean(mask) < 1e-5:  # 如果几乎所有值都被掩码，返回 NaN
            return np.nan
        mask /= np.mean(mask)

        # 计算 MAPE，分母加上一个极小值避免除零
        loss = np.abs(
            np.divide(
                np.subtract(preds, labels).astype('float32'),
                labels.astype('float32') + 1e-8  # 避免直接除以零
            )
        )
        loss = np.nan_to_num(loss * mask)
        return np.mean(loss)


def masked_rmse_np(preds, labels, null_val=np.nan):

    return np.sqrt(masked_mse_np(preds, labels, null_val=null_val))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config.json', help='Path to config file')
    parser.add_argument('--data', help='Path to dataset override')
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_loss(name):
    name = name.lower()
    mae = nn.L1Loss()
    mse = nn.MSELoss()
    if name == 'mae':
        return mae
    if name == 'mse':
        return mse
    if name == 'mae_mse':
        def mixed(pred, target):
            return mae(pred, target) + mse(pred, target)
        return mixed
    raise ValueError(f"Unsupported loss type: {name}")


def build_scheduler(optimizer, cfg):
    sched_cfg = cfg.get('scheduler')
    if not sched_cfg:
        return None
    sched_type = sched_cfg.get('type', 'plateau').lower()
    if sched_type == 'plateau':
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            factor=sched_cfg.get('factor', 0.5),
            patience=sched_cfg.get('patience', 5),
            min_lr=sched_cfg.get('min_lr', 1e-5)
        )
    if sched_type == 'cosine':
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=sched_cfg.get('t_max', 10),
            eta_min=sched_cfg.get('min_lr', 1e-5)
        )
    return None


def main():
    args = parse_args()
    with open(args.config, 'r') as f:
        config = json.load(f)
    dataset_path = args.data or config.get("dataset_path", "data/metr-la.h5")
    set_seed(config.get("random_seed", 42))
    input_length = config["input_length"]
    output_length = config["output_length"]
    diffusion_steps = config.get("diffusion_steps", 2)
    sched_cfg = config.get("scheduled_sampling", {})
    sched_enabled = sched_cfg.get("enabled", False)
    start_ratio = sched_cfg.get("start_ratio", 1.0)
    end_ratio = sched_cfg.get("end_ratio", 0.0)
    decay_epochs = max(1, sched_cfg.get("decay_epochs", 1))

    def teacher_forcing_ratio(epoch):
        if not sched_enabled:
            return 1.0
        progress = min(max(epoch / decay_epochs, 0.0), 1.0)
        return start_ratio + (end_ratio - start_ratio) * progress

    curriculum_cfg = config.get("curriculum", {})
    curriculum_enabled = curriculum_cfg.get("enabled", False)
    start_horizon = max(1, min(output_length, curriculum_cfg.get("start_horizon", output_length)))
    full_epoch = max(1, curriculum_cfg.get("full_horizon_epoch", 1))

    def active_horizon(epoch):
        if not curriculum_enabled:
            return output_length
        if full_epoch <= 1 or epoch >= full_epoch:
            return output_length
        progress = max(epoch - 1, 0) / (full_epoch - 1)
        horizon = int(round(start_horizon + (output_length - start_horizon) * progress))
        return max(1, min(output_length, horizon))

    use_autoregressive = sched_enabled or curriculum_enabled
    env_cfg = config.get("environment_regularization", {})
    env_enabled = env_cfg.get("enabled", False)
    env_weight = env_cfg.get("weight", 0.0)
    env_mode = env_cfg.get("mode", "variance")
    env_irm_lambda = env_cfg.get("irm_lambda", 0.0)
    train_dataset, val_dataset, test_dataset, adj_tensor, support_package, scaler = load_data(
        dataset_path,
        input_length,
        output_length,
        config.get("top_k", 5),
        adjacency_path=config.get("adjacency_path"),
        adjacency_norm=config.get("adjacency_norm", "sym"),
        adjacency_add_self_loops=config.get("adjacency_add_self_loops", False),
        diffusion_steps=diffusion_steps,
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
    # 创建环境平衡采样器
    use_balanced_sampler = config.get("use_balanced_sampler", False)
    if use_balanced_sampler and hasattr(train_dataset, 'env_labels') and train_dataset.env_labels is not None:
        train_sampler = BalancedEnvironmentSampler(
            train_dataset.env_labels.numpy(),
            config["batch_size"]
        )
        train_loader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=config["batch_size"],
            sampler=train_sampler
        )
        print(f"✓ 使用环境平衡采样器 ({support_package['num_environments']}个环境)")
    else:
        train_loader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=config["batch_size"],
            shuffle=True
        )

    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=config["batch_size"], shuffle=False)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=config["batch_size"], shuffle=False)
    num_nodes = adj_tensor.shape[0]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = STModel(
        num_nodes=num_nodes,
        input_length=input_length,
        output_length=output_length,
        temporal_hidden=config.get("temporal_hidden", 64),
        temporal_layers=config.get("temporal_layers", 2),
        spatial_channels=config.get("spatial_channels", 32),
        spatial_layers=config.get("spatial_layers", 2),
        diffusion_steps=diffusion_steps,
        dropout=config.get("dropout", 0.1),
        supports=support_package,
        use_adaptive_adj=config.get("use_adaptive_adj", True),
        adaptive_rank=config.get("adaptive_rank", 8),
        use_spatial_glu=config.get("use_spatial_glu", False),
        use_spatial_residual=config.get("use_spatial_residual", False),
        meta_bases=config.get("meta_bases", 4),
        node_emb_dim=config.get("node_emb_dim", 4),
        low_rank=config.get("low_rank", 8),
        edge_dropout=config.get("edge_dropout", 0.0),
        support_attention=config.get("support_attention", True),
        cross_region_attention=config.get("cross_region_attention", True)
    ).to(device)
    criterion = build_loss(config.get("loss_type", "mae"))
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    scheduler = build_scheduler(optimizer, config)
    best_val = float('inf')
    patience = config.get("patience", 10)
    wait = 0
    grad_clip = config.get("grad_clip", None)
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        train_loss = 0.0
        horizon = active_horizon(epoch)
        tf_ratio = teacher_forcing_ratio(epoch)
        for batch_data in train_loader:
            if len(batch_data) == 3:
                batch_X, batch_Y, batch_env = batch_data
                batch_env = batch_env.to(device)
            else:
                batch_X, batch_Y = batch_data
            batch_X = batch_X.to(device)
            batch_Y = batch_Y.to(device)
            optimizer.zero_grad()
            if use_autoregressive:
                pred_Y = model.autoregressive_predict(
                    batch_X,
                    horizon=horizon,
                    teacher_forcing_ratio=tf_ratio,
                    targets=batch_Y
                )
                target = batch_Y[..., :pred_Y.size(-1)]
            else:
                pred_Y = model(batch_X)
                target = batch_Y
            loss = criterion(pred_Y, target)
            if env_enabled and env_weight > 0:
                env_loss = model.environment_loss(pred_Y, target, criterion,
                                                  mode=env_mode, irm_lambda=env_irm_lambda)
                loss = loss + env_weight * env_loss
            loss.backward()
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            train_loss += loss.item() * batch_X.size(0)
        avg_train = train_loss / len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch_data in val_loader:
                if len(batch_data) == 3:
                    batch_X, batch_Y, _ = batch_data
                else:
                    batch_X, batch_Y = batch_data
                batch_X = batch_X.to(device)
                batch_Y = batch_Y.to(device)
                if use_autoregressive:
                    pred_Y = model.autoregressive_predict(
                        batch_X,
                        horizon=output_length,
                        teacher_forcing_ratio=0.0
                    )
                else:
                    pred_Y = model(batch_X)
                total_target = batch_Y[..., :pred_Y.size(-1)]
                loss = criterion(pred_Y, total_target)
                if env_enabled and env_weight > 0:
                    env_loss = model.environment_loss(pred_Y, total_target, criterion,
                                                      mode=env_mode, irm_lambda=0.0)
                    loss = loss + env_weight * env_loss
                val_loss += loss.item() * batch_X.size(0)
        avg_val = val_loss / len(val_loader.dataset)
        if scheduler and isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(avg_val)
        elif scheduler:
            scheduler.step()
        print(f"Epoch {epoch}: Train {avg_train:.4f}, Val {avg_val:.4f}")
        if avg_val < best_val:
            best_val = avg_val
            wait = 0
            torch.save(model.state_dict(), config["model_save_path"])
        else:
            wait += 1
            if wait >= patience:
                print("Early stopping triggered.")
                break

    model.load_state_dict(torch.load(config["model_save_path"], map_location=device, weights_only=True))
    model.eval()
    null_val = config.get("null_val", np.nan)
    mean_speed = np.asarray(scaler['mean_speed'], dtype=np.float32).reshape(1, -1, 1)
    std_speed = np.asarray(scaler['std_speed'], dtype=np.float32).reshape(1, -1, 1)
    y_true, y_pred = [], []
    with torch.no_grad():
        for batch_data in test_loader:
            if len(batch_data) == 3:
                batch_X, batch_Y, _ = batch_data
            else:
                batch_X, batch_Y = batch_data
            batch_X = batch_X.to(device)
            batch_Y = batch_Y.to(device)
            if use_autoregressive:
                pred_Y = model.autoregressive_predict(
                    batch_X,
                    horizon=output_length,
                    teacher_forcing_ratio=0.0
                )
            else:
                pred_Y = model(batch_X)
            pred_np = pred_Y.cpu().numpy()
            true_np = batch_Y[..., :pred_Y.size(-1)].cpu().numpy()
            y_true.append(true_np * std_speed + mean_speed)
            y_pred.append(pred_np * std_speed + mean_speed)
    y_true = np.concatenate(y_true, axis=0)
    y_pred = np.concatenate(y_pred, axis=0)
    test_mae = masked_mae_np(preds=y_pred, labels=y_true, null_val=null_val)
    test_mape = masked_mape_np(preds=y_pred, labels=y_true, null_val=null_val) * 100.0
    test_rmse = masked_rmse_np(preds=y_pred, labels=y_true, null_val=null_val)
    print(f"Test MAE: {test_mae:.4f}, Test RMSE: {test_rmse:.4f}, Test MAPE: {test_mape:.2f}%")

if __name__ == "__main__":
    main()
