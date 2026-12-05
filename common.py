import os
os.environ['JAX_PLATFORM_NAME'] = 'mps'
os.environ['JAX_MPS_ASYNC_DISPATCH'] = '0'
import jax
import jax.numpy as jnp
from flax import nnx
import optax
import numpy as np
from datetime import datetime
import time
import pandas as pd
import glob
from typing import Optional, Dict, Tuple



def calc_cross_corr_orth(z1: jax.Array, z2: jax.Array, eps: float = 1e-5):
    """
    批次级互相关解耦损失 (DSN / Barlow Twins 经典范式)
    惩罚 z1 与 z2 各维度在整个 Batch 样本上的 Pearson 互相关系数平方
    """
    B = z1.shape[0]
    
    # 1. 沿 Batch 维度中心化 (减均值)
    z1_c = z1 - jnp.mean(z1, axis=0, keepdims=True)
    z2_c = z2 - jnp.mean(z2, axis=0, keepdims=True)
    
    # 2. 沿 Batch 维度做方差归一化
    var1 = jnp.sqrt(jnp.var(z1_c, axis=0, keepdims=True) + eps)
    var2 = jnp.sqrt(jnp.var(z2_c, axis=0, keepdims=True) + eps)
    z1_norm = z1_c / var1
    z2_norm = z2_c / var2
    
    # 3. 计算互相关矩阵 C: 形状为 (d1, d2)
    corr_matrix = jnp.matmul(z1_norm.T, z2_norm) / B
    
    # 4. 惩罚所有相关系数的平方均值
    return jnp.mean(corr_matrix ** 2)



def compute_metrics_cpu(probs, labels):
    """在 CPU 上计算 AUC 和 KS"""
    from sklearn.metrics import roc_auc_score
    p = np.asarray(probs, dtype=np.float32)
    y = np.asarray(labels, dtype=np.float32)
    auc = roc_auc_score(y, p)
    desc = np.argsort(p)[::-1]
    y_sorted = y[desc]
    n_pos = y.sum()
    n_neg = len(y) - n_pos
    tpr = np.cumsum(y_sorted) / max(n_pos, 1)
    fpr = np.cumsum(1 - y_sorted) / max(n_neg, 1)
    ks = float(np.max(np.abs(tpr - fpr)))
    return auc, ks


def compute_adaptive_ece_cpu(
    probs,
    labels,
    n_bins: int = 10,
) -> Tuple[float, float]:
    """
    在 CPU 上计算等频分箱自适应期望校准误差 (Equal-Frequency Adaptive ECE, 未加权)
    以及最低风险十分位校准误差 (Lowest-Risk Decile ECE, 未加权):
    - 按预测概率升序排列并等频切分为 n_bins 个分箱 B_1, ..., B_M
    - Adaptive ECE = (1 / M) * Σ_b |mean(y[B_b]) - mean(p[B_b])|
    - Lowest-Risk Decile ECE = |mean(y[B_1]) - mean(p[B_1])|
    """
    if n_bins < 1:
        raise ValueError(f"n_bins 必须 >= 1，当前传入: {n_bins}")
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if len(p) == 0:
        raise ValueError("probs 不能为空")

    order = np.argsort(p, kind="mergesort")
    bins = [b for b in np.array_split(order, n_bins) if len(b) > 0]
    bin_errors = [abs(float(np.mean(y[b])) - float(np.mean(p[b]))) for b in bins]
    adaptive_ece = float(np.mean(bin_errors))
    lowest_decile_ece = float(bin_errors[0])
    return adaptive_ece, lowest_decile_ece

def calc_cka_orth(z1: jax.Array, z2: jax.Array, eps: float = 1e-8) -> jax.Array:
    """
    基于线性中心核对齐 (Linear CKA, Kornblith et al., ICML 2019) 的表征正交解耦损失:
        CKA(Z1, Z2) = ||Z1_c^T Z2_c||_F^2 / (||Z1_c^T Z1_c||_F * ||Z2_c^T Z2_c||_F + eps)
    利用特征空间迹恒等式 Tr(K_c L_c) = ||Z1_c^T Z2_c||_F^2 将复杂度从 O(B^2) 降至 O(B d^2)，
    取值范围 [0, 1]，越接近 0 表示两路表征子空间越独立正交。
    """
    z1_c = z1 - jnp.mean(z1, axis=0, keepdims=True)
    z2_c = z2 - jnp.mean(z2, axis=0, keepdims=True)

    cross = jnp.matmul(z1_c.T, z2_c)
    self1 = jnp.matmul(z1_c.T, z1_c)
    self2 = jnp.matmul(z2_c.T, z2_c)

    hsic_12 = jnp.sum(cross ** 2)
    norm1 = jnp.sqrt(jnp.sum(self1 ** 2) + eps)
    norm2 = jnp.sqrt(jnp.sum(self2 ** 2) + eps)
    return hsic_12 / (norm1 * norm2 + eps)


def compute_orth_loss(
    z_s: jax.Array,
    z_st: jax.Array,
    z_lt: jax.Array,
    orth_type: str = "cka",
) -> jax.Array:
    """计算三路因果表征 (z_s, z_st, z_lt) 两两之间的总正交损失 (默认采用 Linear CKA)。"""
    fn = calc_cka_orth if orth_type == "cka" else calc_cross_corr_orth
    return (fn(z_s, z_st) + fn(z_s, z_lt) + fn(z_st, z_lt)) / 3.0


def compute_loss_hard(
    outputs: Dict[str, jax.Array],
    y_st: jax.Array,
    y_lt: jax.Array,
    weights: Dict[str, float]
) -> Tuple[jax.Array, Dict[str, jax.Array]]:
    
    # 1. 主预测损失 (BCE 交叉熵)
    loss_task_st = jnp.mean(optax.sigmoid_binary_cross_entropy(outputs["logit_st"], y_st))
    loss_task_lt = jnp.mean(optax.sigmoid_binary_cross_entropy(outputs["logit_lt"], y_lt))
    loss_task = loss_task_st + loss_task_lt

    orth_type = weights.get("orth_type", "cka")
    loss_orth = compute_orth_loss(outputs["z_s"], outputs["z_st"], outputs["z_lt"], orth_type=orth_type)
    total_loss = loss_task + weights.get("w_orth", 0.0) * loss_orth

    metrics = {
        "loss_total": total_loss,
        "loss_task": loss_task,
        "loss_task_st": loss_task_st,
        "loss_task_lt": loss_task_lt,
        "loss_orth": loss_orth,
    }
    return total_loss, metrics


def compute_bin_edges(X: np.ndarray, n_bins: int = 16, min_bin_width: float = 1e-6) -> np.ndarray:
    """
    计算每个特征维度的分位数切分点 (模拟 LightGBM 的直方图分箱)，并合并相邻相等或过近的分位数边界。
    合并后按原维度填充至 (num_features, n_bins + 1)，右侧填充该特征的最大边界值。
    返回: bin_edges 矩阵，形状为 (num_features, n_bins + 1)
    """
    quantiles = np.linspace(0, 100, n_bins + 1)
    raw_edges = np.percentile(X, quantiles, axis=0).T.astype(np.float32)  # (D, n_bins + 1)
    D, T_plus_1 = raw_edges.shape
    edges = np.empty((D, T_plus_1), dtype=np.float32)

    for j in range(D):
        row = raw_edges[j]
        kept = [float(row[0])]
        for val in row[1:]:
            v = float(val)
            # 在 float32 精度下比较，确保进入 PLE 后 valid_mask 严格前缀连续
            if np.float32(v) - np.float32(kept[-1]) > min_bin_width:
                kept.append(v)
        # 尽量保留原始最大边界，同时不引入 <= min_bin_width 的极窄末尾分箱
        last_val = float(row[-1])
        if last_val > kept[-1] and len(kept) >= 2:
            kept[-1] = last_val

        m = len(kept)
        edges[j, :m] = kept
        if m < T_plus_1:
            edges[j, m:] = kept[-1]

    return edges