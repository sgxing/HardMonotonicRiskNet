import os
# ---- ★ 可复现性 (Mac M5 / Apple Silicon + Metal 后端) ----
os.environ['JAX_PLATFORM_NAME'] = 'mps'
os.environ['JAX_MPS_ASYNC_DISPATCH'] = '0'
import argparse
import gc
import sys
import time
from typing import Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
from flax import nnx
import optax
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import model
import common
import train as train_mod
from read_and_feature import load_data, normalize_dataset_name
from train import (
    train_single_seed_hard_monotonic,
    evaluate_hard,
    to_device_arrays,
    run_10_seeds_hard_monotonic,
    run_10_seeds_base_mtl,
    run_10_seeds_mlp_stl,
    run_10_seeds_hist_gbdt,
    run_10_seeds_nnet_survival,
    run_10_seeds_tabm,
    run_10_seeds_ple,
    run_model_experiment,
    run_benchmark,
    tune_hist_gbdt,
    MODEL_DISPATCHER,
)


# ====================================================================
# 两级可解释性归因分析 (Two-Tier Directional Reject-Reason Attribution)
# 对应论文 6.3 节两级归因 与 6.4 节贷后预警实证:
# 第 1 步: 宏观机制诊断 (Macro Diagnosis) 与 典型样本筛选 (Case A / Case B)
# 第 2 步: 微观特征追踪 (Micro Feature Tracing) — JAX m=50 步 Integrated Gradients
# ====================================================================

def _forward_sequential_eval(seq: nnx.Sequential, x: jax.Array) -> jax.Array:
    """无状态遍历 Sequential 前向，跳过 nnx.Dropout 以避免 JAX trace 期间状态变更。"""
    h = x
    for layer in seq.layers:
        if isinstance(layer, nnx.Dropout):
            continue
        h = layer(h)
    return h


def _forward_mlp_core(model_net: model.HardMonotonicRiskNet, xt: jax.Array) -> Tuple[jax.Array, jax.Array]:
    """共享无状态前向核心 (输入为已过 PLE 的二维特征 xt ∈ R^(B, D))。"""
    z_s = _forward_sequential_eval(model_net.enc_s, xt)
    z_st = _forward_sequential_eval(model_net.enc_st, xt)
    z_lt = _forward_sequential_eval(model_net.enc_lt, xt)

    concat_st = jnp.concatenate([z_s, z_st], axis=-1)
    logit_st = _forward_sequential_eval(model_net.head_short, concat_st).squeeze(-1)

    concat_lt = jnp.concatenate([z_s, z_lt], axis=-1)
    raw_delta = _forward_sequential_eval(model_net.head_long_delta, concat_lt).squeeze(-1)
    delta_logit = jax.nn.softplus(raw_delta)
    return logit_st, delta_logit


def forward_pure(model_net: model.HardMonotonicRiskNet, x: jax.Array) -> Dict[str, jax.Array]:
    """
    定义无状态/抗追踪中断纯函数 (Bypassing Dropout Mutation in JAX Trace)
    """
    squeeze_back = (x.ndim == 1)
    x_in = x[None, :] if squeeze_back else x
    x_enc = model_net.ple(x_in) if model_net.ple is not None else x_in

    logit_st, delta_logit = _forward_mlp_core(model_net, x_enc)
    logit_lt = logit_st + delta_logit
    pred_st = jax.nn.sigmoid(logit_st)
    pred_lt = jnp.maximum(pred_st, jax.nn.sigmoid(logit_lt))

    if squeeze_back:
        return {
            'logit_st': logit_st[0], 'logit_lt': logit_lt[0],
            'delta_logit': delta_logit[0], 'pred_st': pred_st[0], 'pred_lt': pred_lt[0]
        }
    return {
        'logit_st': logit_st, 'logit_lt': logit_lt,
        'delta_logit': delta_logit, 'pred_st': pred_st, 'pred_lt': pred_lt
    }


def forward_mlp_xtilde(model_net: model.HardMonotonicRiskNet, x_tilde: jax.Array) -> Dict[str, jax.Array]:
    """
    直接接收 PLE 分箱后的隐表征 x_tilde 进行 MLP 前向推理
    """
    squeeze = (x_tilde.ndim == 1)
    xt = x_tilde[None, :] if squeeze else x_tilde
    logit_st, delta_logit = _forward_mlp_core(model_net, xt)

    if squeeze:
        return {'logit_st': logit_st[0], 'delta_logit': delta_logit[0]}
    return {'logit_st': logit_st, 'delta_logit': delta_logit}


def compute_ig(
    model_net: model.HardMonotonicRiskNet,
    x_sample: jax.Array,
    x_base: jax.Array,
    target_func: str = 'logit_st',
    m: int = 300,
    method: str = 'trapz',
) -> Tuple[jax.Array, float, float, float, float]:
    """
    JAX 向量化计算 m 步 Integrated Gradients (完备性积分梯度)。
    默认采用复合梯形求积 (Composite Trapezoidal Rule)，消除右端点黎曼和在 ReLU 折点及小差值下的 O(1/m) 边界截断误差。
    """
    t0 = time.time()
    x_tilde = model_net.ple(x_sample[None, :])[0] if model_net.ple is not None else x_sample
    x_tilde_base = model_net.ple(x_base[None, :])[0] if model_net.ple is not None else x_base

    diff_tilde = x_tilde - x_tilde_base
    if method == 'trapz':
        alphas = jnp.linspace(0.0, 1.0, m + 1)
        quad_weights = jnp.full((m + 1,), 1.0 / m, dtype=jnp.float32)
        quad_weights = quad_weights.at[0].set(0.5 / m).at[-1].set(0.5 / m)
    elif method == 'midpoint':
        alphas = (jnp.arange(m, dtype=jnp.float32) + 0.5) / m
        quad_weights = jnp.full((m,), 1.0 / m, dtype=jnp.float32)
    else:
        alphas = jnp.linspace(1.0 / m, 1.0, m)
        quad_weights = jnp.full((m,), 1.0 / m, dtype=jnp.float32)

    xt_path = x_tilde_base[None, :] + alphas[:, None] * diff_tilde[None, :]

    if target_func == 'logit_st':
        def sf(xt):
            return forward_mlp_xtilde(model_net, xt)['logit_st']
    elif target_func == 'delta_lt':
        def sf(xt):
            return forward_mlp_xtilde(model_net, xt)['delta_logit']
    else:
        raise ValueError(f"未知目标函数: {target_func}")

    grad_fn = jax.vmap(jax.grad(sf))
    grads = grad_fn(xt_path)  # (n_pts, D)
    avg_grads = jnp.sum(grads * quad_weights[:, None], axis=0)  # (D,)
    attr = diff_tilde * avg_grads  # (D,)

    f_x = float(sf(x_tilde))
    f_base = float(sf(x_tilde_base))
    delta_f = f_x - f_base

    sum_attr = float(jnp.sum(attr))
    completeness_err = abs(sum_attr - delta_f) / (abs(delta_f) + 1e-7)
    elapsed_ms = (time.time() - t0) * 1000.0

    return attr, delta_f, sum_attr, completeness_err, elapsed_ms


def print_case_report(
    case_name: str,
    case_type: str,
    idx: int,
    p_st: float,
    p_lt: float,
    dL_st: float,
    dL_lt: float,
    target_name: str,
    df: float,
    sum_attr: float,
    err: float,
    elapsed_ms: float,
    attr: jax.Array,
    x_raw: np.ndarray,
    x_base_raw: np.ndarray,
    feature_names_arr: np.ndarray,
    m: int = 300,
):
    print("\n" + "=" * 80)
    print(f"【{case_name}】: {case_type} (测试集样本 Index: {idx})")
    print("=" * 80)
    print(f"1. 宏观机制诊断 (Macro Diagnosis):")
    print(f"   • 预测违约概率:  p_st = {p_st*100:6.3f}%,  p_lt = {p_lt*100:6.3f}%")
    print(f"   • 基线超额风险:  ΔL_st(x) = {dL_st:+7.4f},  ΔL_lt(x) = {dL_lt:+7.4f}")
    rel = ">" if dL_st > dL_lt else "<"
    print(f"   • 机制判定:      ΔL_st(x) {rel} ΔL_lt(x) → 归因主导函数 F*(x) = {target_name}")
    print(f"\n2. 微观特征归因完备性校验 (m={m} 步 Integrated Gradients, 耗时 {elapsed_ms:.1f}ms):")
    print(f"   • 理论目标差值 F*(x) - F*(x'): {df:+8.4f}")
    print(f"   • 归因累加总和 Σ Attr_j(x):    {sum_attr:+8.4f}")
    print(f"   • 完备性公理误差 (Completeness Error): {err*100:.4f}%  {'✓ 满足 < 1% (直接呼应正文 6.3 节)' if err < 0.01 else '✗'}")

    pos_mask = attr > 0
    total_pos = float(jnp.sum(attr[pos_mask]))
    top4_idx = np.argsort(-np.array(attr))[:4]

    print(f"\n3. 正向风险归因 Top-4 核心特征 (总正向归因值 = {total_pos:.4f}):")
    print(f"   {'排名':<4}{'特征字段名':<30}{'样本原始值':>12}{'优良基线值':>12}{'归因值 Attr':>14}{'占比(%)':>10}")
    print("   " + "-" * 84)
    cum_pct = 0.0
    for rank, feat_i in enumerate(top4_idx, 1):
        v_attr = float(attr[feat_i])
        pct = (v_attr / total_pos) * 100.0 if total_pos > 0 else 0.0
        cum_pct += pct
        fname = feature_names_arr[feat_i]
        raw_val = float(x_raw[feat_i])
        b_val = float(x_base_raw[feat_i])
        print(f"   Top{rank:<2}{fname:<30}{raw_val:>12.3f}{b_val:>12.3f}{v_attr:>+14.4f}{pct:>9.2f}%")
    print("   " + "-" * 84)
    print(f"   Top-4 特征累计驱动贡献度: {cum_pct:.2f}%")


def run_case_attribution(
    model_net: model.HardMonotonicRiskNet,
    data: Dict[str, np.ndarray],
    m: int = 300,
    eval_batch_size: int = 2048,
    dataset: str = "lending_club",
):
    """
    两级可解释性归因分析入口函数 (与 lend_IG.ipynb 严格对齐)
    """
    print("\n" + "=" * 80)
    print("🔍 正在启动两级可解释性归因分析 (Two-Tier Directional Reject-Reason Attribution)...")
    print("=" * 80)

    X_train = data["X_train"]
    y_train_mob3 = data["y_train_mob3"]
    y_train_mob6 = data["y_train_mob6"]
    X_test = data["X_test"]
    y_test_mob3 = data["y_test_mob3"]
    y_test_mob6 = data["y_test_mob6"]
    feature_names_arr = np.array(data["feature_names"])

    # 1. 计算训练集非违约样本中位数作为参考基线 x'
    non_default_mask = (y_train_mob3 == 0) & (y_train_mob6 == 0)
    x_baseline = np.median(X_train[non_default_mask], axis=0)
    x_baseline_jax = jnp.asarray(x_baseline, dtype=jnp.float32)

    base_pred = forward_pure(model_net, x_baseline_jax)
    base_logit_st = float(base_pred['logit_st'])
    base_delta_lt = float(base_pred['delta_logit'])
    base_p_st = float(base_pred['pred_st'])
    base_p_lt = float(base_pred['pred_lt'])

    print(f"[基线样本 x'] 优良非违约客群特征中位数 (N_non_def={int(non_default_mask.sum()):,}):")
    print(f"  logit_st(x') = {base_logit_st:.4f} (p_st = {base_p_st*100:.3f}%)")
    print(f"  Δ_lt(x')     = {base_delta_lt:.4f} (p_lt = {base_p_lt*100:.3f}%)")

    # 2. 批量扫描测试集评估宏观机制差值 ΔL_st 与 ΔL_lt
    N_test = len(X_test)
    logits_st_list, deltas_lt_list = [], []
    preds_st_list, preds_lt_list = [], []

    for i in range(0, N_test, eval_batch_size):
        xb = jnp.asarray(X_test[i:i+eval_batch_size], dtype=jnp.float32)
        out_b = forward_pure(model_net, xb)
        logits_st_list.append(np.asarray(out_b['logit_st']))
        deltas_lt_list.append(np.asarray(out_b['delta_logit']))
        preds_st_list.append(np.asarray(out_b['pred_st']))
        preds_lt_list.append(np.asarray(out_b['pred_lt']))

    logits_st_all = np.concatenate(logits_st_list)
    deltas_lt_all = np.concatenate(deltas_lt_list)
    preds_st_all = np.concatenate(preds_st_list)
    preds_lt_all = np.concatenate(preds_lt_list)

    delta_L_st_all = logits_st_all - base_logit_st
    delta_L_lt_all = deltas_lt_all - base_delta_lt

    # 3. 严格按照论文与业务逻辑筛选典型样本
    # Case A: y_st=1, y_lt=1, 且模型诊断 ΔL_st(x) > ΔL_lt(x)
    mask_A = (y_test_mob3 == 1) & (y_test_mob6 == 1) & (delta_L_st_all > delta_L_lt_all)
    idx_candidates_A = np.where(mask_A)[0]
    if len(idx_candidates_A) == 0:
        idx_candidates_A = np.where((y_test_mob3 == 1) & (y_test_mob6 == 1))[0]
    if len(idx_candidates_A) == 0:
        print("⚠️ 当前测试集未找到符合 Case A (y_st=1, y_lt=1) 的样本，跳过 Case A 归因。")
        case_A_idx = None
    else:
        diff_A = delta_L_st_all[idx_candidates_A] - delta_L_lt_all[idx_candidates_A]
        case_A_idx = int(idx_candidates_A[np.argmax(diff_A)])

    # Case B: y_st=0, y_lt=1, 模型诊断长期主导 ΔL_lt(x) > ΔL_st(x), 且短期未显著抬升而长期增量风险显著为正
    base_B = (y_test_mob3 == 0) & (y_test_mob6 == 1)
    dom_B = base_B & (delta_L_lt_all > delta_L_st_all)
    candidate_masks_B = [
        dom_B & (delta_L_lt_all > 0.5) & (delta_L_st_all <= 0.5),
        dom_B & (delta_L_lt_all > 0.5),
        dom_B & (delta_L_lt_all > 0.1),
        dom_B,
        base_B,
    ]
    idx_candidates_B = np.array([], dtype=np.int64)
    for m_b in candidate_masks_B:
        idx_candidates_B = np.where(m_b)[0]
        if len(idx_candidates_B) > 0:
            break

    if len(idx_candidates_B) == 0:
        print("⚠️ 当前测试集未找到符合 Case B (y_st=0, y_lt=1) 的样本，跳过 Case B 归因。")
        case_B_idx = None
    else:
        # 优先选取长期增量风险 ΔL_lt(x) 最显著的典型样本，兼顾业务典型性与 IG 完备性数值稳定性
        case_B_idx = int(idx_candidates_B[np.argmax(delta_L_lt_all[idx_candidates_B])])

    print(f"\n[典型样本诊断筛选] 数据集={dataset} | 测试集总数: {N_test:,}")
    print(f"  符合 Case A 候选数: {len(idx_candidates_A):,} 例 (入选样本 Index={case_A_idx})")
    print(f"  符合 Case B 候选数: {len(idx_candidates_B):,} 例 (入选样本 Index={case_B_idx})")

    # 4. 执行 Case A 与 Case B 的 Integrated Gradients
    if case_A_idx is not None:
        xA = jnp.asarray(X_test[case_A_idx], dtype=jnp.float32)
        attr_A, df_A, sum_attr_A, err_A, time_A = compute_ig(model_net, xA, x_baseline_jax, target_func='logit_st', m=m)
        print_case_report(
            case_name="Case A",
            case_type="短期急性/欺诈型样本 (y_st=1, y_lt=1, 前两期即逾期违约)",
            idx=case_A_idx,
            p_st=float(preds_st_all[case_A_idx]),
            p_lt=float(preds_lt_all[case_A_idx]),
            dL_st=float(delta_L_st_all[case_A_idx]),
            dL_lt=float(delta_L_lt_all[case_A_idx]),
            target_name="logit_st(x)",
            df=df_A,
            sum_attr=sum_attr_A,
            err=err_A,
            elapsed_ms=time_A,
            attr=attr_A,
            x_raw=X_test[case_A_idx],
            x_base_raw=x_baseline,
            feature_names_arr=feature_names_arr,
            m=m,
        )

    if case_B_idx is not None:
        xB = jnp.asarray(X_test[case_B_idx], dtype=jnp.float32)
        attr_B, df_B, sum_attr_B, err_B, time_B = compute_ig(model_net, xB, x_baseline_jax, target_func='delta_lt', m=m)
        print_case_report(
            case_name="Case B",
            case_type="长期杠杆恶化型样本 (y_st=0, y_lt=1, 前两期正常、第3-6期才违约)",
            idx=case_B_idx,
            p_st=float(preds_st_all[case_B_idx]),
            p_lt=float(preds_lt_all[case_B_idx]),
            dL_st=float(delta_L_st_all[case_B_idx]),
            dL_lt=float(delta_L_lt_all[case_B_idx]),
            target_name="Δ_lt(x) ≡ softplus(δ_lt(x))",
            df=df_B,
            sum_attr=sum_attr_B,
            err=err_B,
            elapsed_ms=time_B,
            attr=attr_B,
            x_raw=X_test[case_B_idx],
            x_base_raw=x_baseline,
            feature_names_arr=feature_names_arr,
            m=m,
        )


# ====================================================================
# 超参数敏感性分析与顶刊绘图 (整合自 plot_density.ipynb)
# 1. 正交权重 λ_orth (w_orth) 敏感性分析
# 2. PLE 分箱分辨率 T (n_bins) 敏感性分析
# 3. 优化器权重衰减 weight_decay (wd) 敏感性分析
# 4. 训练批次大小 batch_size (bs) 敏感性分析
# ====================================================================

SENSITIVITY_SPECS = {
    "orth": {
        "name": "正交权重 λ_orth",
        "param_col": "w_orth",
        "raw_csv": "orth_sensitivity_10seeds_raw.csv",
        "summary_csv": "orth_sensitivity_10seeds_summary.csv",
        "fig_stem": "fig_orth_sensitivity_10seeds",
        "selected_val": 0.15,
        "selected_label": r"Selected ($\lambda_{\mathrm{orth}}=0.15$)",
        "title_auc": r"(a) Discrimination: AUC vs. $\lambda_{\mathrm{orth}}$",
        "title_ks": r"(b) Separation: KS vs. $\lambda_{\mathrm{orth}}$",
        "title_loss": r"(c) Calibration: LogLoss vs. $\lambda_{\mathrm{orth}}$ (Lower is Better)",
        "xlabel": r"Orthogonal Regularization Weight ($\lambda_{\mathrm{orth}}$)",
        "fallback_data": {
            "w_orth": [0.0, 0.01, 0.05, 0.1, 0.2, 0.5],
            "auc_mob3_m": [0.8325, 0.8322, 0.8325, 0.8320, 0.8316, 0.8321],
            "auc_mob3_s": [0.0010, 0.0014, 0.0014, 0.0014, 0.0015, 0.0013],
            "auc_mob6_m": [0.7730, 0.7727, 0.7727, 0.7723, 0.7727, 0.7726],
            "auc_mob6_s": [0.0012, 0.0013, 0.0014, 0.0016, 0.0016, 0.0012],
            "ks_mob3_m":  [0.5094, 0.5109, 0.5112, 0.5107, 0.5095, 0.5105],
            "ks_mob3_s":  [0.0026, 0.0030, 0.0023, 0.0025, 0.0026, 0.0023],
            "ks_mob6_m":  [0.4009, 0.4003, 0.4010, 0.4003, 0.4016, 0.4015],
            "ks_mob6_s":  [0.0014, 0.0025, 0.0029, 0.0029, 0.0028, 0.0023],
            "loss_mob3_m": [0.1786, 0.1785, 0.1785, 0.1783, 0.1787, 0.1786],
            "loss_mob3_s": [0.0009, 0.0009, 0.0006, 0.0008, 0.0009, 0.0008],
            "loss_mob6_m": [0.2962, 0.2962, 0.2962, 0.2962, 0.2960, 0.2962],
            "loss_mob6_s": [0.0008, 0.0007, 0.0007, 0.0006, 0.0007, 0.0006],
        },
    },
    "bins": {
        "name": "PLE 分箱分辨率 T (n_bins)",
        "param_col": "n_bins",
        "raw_csv": "bins_sensitivity_10seeds_raw.csv",
        "summary_csv": "bins_sensitivity_10seeds_summary.csv",
        "fig_stem": "fig_bins_sensitivity_10seeds",
        "selected_val": 20,
        "selected_label": r"Selected ($T=20$)",
        "title_auc": r"(a) Discrimination: AUC vs. Resolution ($\boldsymbol{T}$)",
        "title_ks": r"(b) Separation: KS vs. Resolution ($\boldsymbol{T}$)",
        "title_loss": r"(c) Calibration: LogLoss vs. Resolution ($\boldsymbol{T}$) (Lower is Better)",
        "xlabel": r"Quantile Binning Resolution bins ($\boldsymbol{T}$)",
        "fallback_data": {
            "n_bins": [4, 8, 12, 16, 20],
            "auc_mob3_m": [0.8318, 0.8315, 0.8320, 0.8320, 0.8319],
            "auc_mob3_s": [0.0013, 0.0016, 0.0015, 0.0014, 0.0016],
            "auc_mob6_m": [0.7720, 0.7717, 0.7723, 0.7723, 0.7727],
            "auc_mob6_s": [0.0013, 0.0014, 0.0015, 0.0016, 0.0017],
            "ks_mob3_m":  [0.5085, 0.5094, 0.5097, 0.5107, 0.5095],
            "ks_mob3_s":  [0.0023, 0.0034, 0.0030, 0.0025, 0.0025],
            "ks_mob6_m":  [0.3992, 0.3991, 0.4001, 0.4003, 0.4011],
            "ks_mob6_s":  [0.0032, 0.0029, 0.0024, 0.0029, 0.0027],
            "loss_mob3_m": [0.1786, 0.1785, 0.1785, 0.1783, 0.1785],
            "loss_mob3_s": [0.0010, 0.0008, 0.0008, 0.0008, 0.0008],
            "loss_mob6_m": [0.2967, 0.2966, 0.2964, 0.2962, 0.2962],
            "loss_mob6_s": [0.0007, 0.0006, 0.0006, 0.0006, 0.0009],
        },
    },
    "weight_decay": {
        "name": "权重衰减 weight_decay",
        "param_col": "weight_decay",
        "raw_csv": "weight_decay_sensitivity_10seeds_raw.csv",
        "summary_csv": "weight_decay_sensitivity_10seeds_summary.csv",
        "fig_stem": "fig_weight_decay_sensitivity_10seeds",
        "selected_val": 0.1,
        "selected_label": r"Selected ($\mathrm{wd}=0.10$)",
        "title_auc": r"(a) Discrimination: AUC vs. Weight Decay",
        "title_ks": r"(b) Separation: KS vs. Weight Decay",
        "title_loss": r"(c) Calibration: LogLoss vs. Weight Decay (Lower is Better)",
        "xlabel": r"AdamW Weight Decay ($\lambda_{\mathrm{wd}}$)",
    },
    "batch_size": {
        "name": "批次大小 batch_size",
        "param_col": "batch_size",
        "raw_csv": "batch_size_sensitivity_10seeds_raw.csv",
        "summary_csv": "batch_size_sensitivity_10seeds_summary.csv",
        "fig_stem": "fig_batch_size_sensitivity_10seeds",
        "selected_val": 512,
        "selected_label": r"Selected ($B=512$)",
        "title_auc": r"(a) Discrimination: AUC vs. Batch Size ($B$)",
        "title_ks": r"(b) Separation: KS vs. Batch Size ($B$)",
        "title_loss": r"(c) Calibration: LogLoss vs. Batch Size ($B$) (Lower is Better)",
        "xlabel": r"Mini-Batch Size ($B$)",
    },
    "orth_cka": {
        "name": "正交权重与 CKA Loss (λ_orth vs. CKA_Loss)",
        "param_col": "w_orth",
        "raw_csv": "orth_cka_sensitivity_10seeds_raw.csv",
        "summary_csv": "orth_cka_sensitivity_10seeds_summary.csv",
        "fig_stem": "fig_orth_cka_sensitivity_10seeds",
        "title_cka": r"Subspace Orthogonality: Valid CKA Loss vs. $\lambda_{\mathrm{orth}}$",
        "xlabel": r"Orthogonal Regularization Weight ($\lambda_{\mathrm{orth}}$)",
    },
}

INT_PARAM_COLS = {"n_bins", "batch_size"}


def _normalize_mob_columns(df: pd.DataFrame) -> pd.DataFrame:
    """将历史 CSV 中的 *_mob2* 列名兼容映射为 *_mob3*。"""
    rename_map = {}
    for col in df.columns:
        if "mob2" in col:
            new_col = col.replace("mob2", "mob3")
            if new_col not in df.columns:
                rename_map[col] = new_col
    return df.rename(columns=rename_map) if rename_map else df


def aggregate_sensitivity_summary(df_raw: pd.DataFrame, param_col: str, summary_path: str) -> pd.DataFrame:
    """
    对多随机种子敏感性实验原始明细 CSV 按超参分组聚合 Mean ± Std。
    同时先在每个 Seed 内求 MOB3 与 MOB6 均值，再跨 Seed 计算均值与标准差。
    """
    df_calc = _normalize_mob_columns(df_raw.copy())
    df_calc["auc_avg"] = 0.5 * (df_calc["auc_mob3"] + df_calc["auc_mob6"])
    df_calc["ks_avg"] = 0.5 * (df_calc["ks_mob3"] + df_calc["ks_mob6"])
    df_calc["logloss_avg"] = 0.5 * (df_calc["logloss_mob3"] + df_calc["logloss_mob6"])

    has_orth_loss = "loss_orth" in df_calc.columns
    agg_dict = {
        "auc_mob6": ["mean", "std"],
        "ks_mob6": ["mean", "std"],
        "logloss_mob6": ["mean", "std"],
        "auc_mob3": ["mean", "std"],
        "ks_mob3": ["mean", "std"],
        "logloss_mob3": ["mean", "std"],
        "auc_avg": ["mean", "std"],
        "ks_avg": ["mean", "std"],
        "logloss_avg": ["mean", "std"],
    }
    col_names = [
        param_col,
        "auc_mob6_m", "auc_mob6_s", "ks_mob6_m", "ks_mob6_s", "loss_mob6_m", "loss_mob6_s",
        "auc_mob3_m", "auc_mob3_s", "ks_mob3_m", "ks_mob3_s", "loss_mob3_m", "loss_mob3_s",
        "auc_avg_m", "auc_avg_s", "ks_avg_m", "ks_avg_s", "loss_avg_m", "loss_avg_s",
    ]
    if has_orth_loss:
        agg_dict["loss_orth"] = ["mean", "std"]
        col_names.extend(["loss_orth_m", "loss_orth_s"])

    summary = df_calc.groupby(param_col).agg(agg_dict).reset_index()
    summary.columns = col_names
    # 若仅运行单种子，std 为 NaN，填充 0.0 以保障绘图阴影带不报错
    std_cols = [c for c in summary.columns if c.endswith("_s")]
    summary[std_cols] = summary[std_cols].fillna(0.0)
    summary = summary.sort_values(param_col).reset_index(drop=True)
    summary.to_csv(summary_path, index=False)

    print("\n" + "=" * 95)
    print(f"📊 {param_col} 敏感性统计汇总表 (Mean ± Std) -> 已保存至 {summary_path}:")
    print("=" * 95)
    print(summary.to_string(index=False))
    return summary


def _get_dynamic_limits(y1_m: np.ndarray, y1_s: np.ndarray, y2_m: Optional[np.ndarray] = None, y2_s: Optional[np.ndarray] = None, pad_ratio: float = 0.22) -> Tuple[float, float]:
    low = float(np.min(y1_m - y1_s))
    high = float(np.max(y1_m + y1_s))
    if y2_m is not None and y2_s is not None:
        low = min(low, float(np.min(y2_m - y2_s)))
        high = max(high, float(np.max(y2_m + y2_s)))
    span = max(high - low, 0.01)
    return low - span * pad_ratio, high + span * pad_ratio


def _setup_matplotlib(show_plots: bool):
    import matplotlib
    if not show_plots:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    return plt


def _save_sensitivity_figure(plt, fig, fig_stem: str, out_dir: str, dataset: str, show_plots: bool, desc: str, file_prefix: str = "") -> Tuple[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    ds = normalize_dataset_name(dataset)
    prefix = "" if ds == "lending_club" else f"{ds}_"
    png_path = os.path.join(out_dir, f"{prefix}{file_prefix}{fig_stem}.png")
    pdf_path = os.path.join(out_dir, f"{prefix}{file_prefix}{fig_stem}.pdf")
    plt.tight_layout()
    plt.savefig(png_path, dpi=600, bbox_inches="tight")
    plt.savefig(pdf_path, bbox_inches="tight")
    if show_plots:
        plt.show()
    plt.close(fig)
    print(f"✓ {desc}已保存: {png_path} (600 DPI) & {pdf_path}")
    return png_path, pdf_path


def plot_sensitivity_figure(
    mode: str,
    summary_df: pd.DataFrame,
    out_dir: str = ".",
    show_plots: bool = False,
    dataset: str = "lending_club",
    file_prefix: str = "",
) -> Tuple[str, str]:
    """
    绘制 1x3 参数敏感性分析图 (a) AUC, (b) KS, (c) LogLoss (带 ±1 Std 置信区间)，
    并导出 600 DPI PNG 与矢量 PDF。
    """
    plt = _setup_matplotlib(show_plots)

    spec = SENSITIVITY_SPECS[mode]
    param_col = spec["param_col"]
    df_plot = summary_df.sort_values(param_col).copy()

    param_vals = list(df_plot[param_col])
    x_indices = np.arange(len(param_vals))
    x_labels = [str(int(v)) if param_col in INT_PARAM_COLS else str(v) for v in param_vals]

    selected_val = spec["selected_val"]
    idx_opt = next((i for i, v in enumerate(param_vals) if abs(float(v) - float(selected_val)) < 1e-9), None)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=300)

    panel_configs = [
        (
            axes[0],
            "auc_mob3_m", "auc_mob3_s", "MOB3 AUC", "o", "#1f77b4",
            "auc_mob6_m", "auc_mob6_s", "MOB6 AUC", "s", "#2ca02c",
            spec["title_auc"], "AUC Score (10-Seed Mean ± Std)",
        ),
        (
            axes[1],
            "ks_mob3_m", "ks_mob3_s", "MOB3 KS", "^", "#ff7f0e",
            "ks_mob6_m", "ks_mob6_s", "MOB6 KS", "d", "#d62728",
            spec["title_ks"], "KS Statistic (10-Seed Mean ± Std)",
        ),
        (
            axes[2],
            "loss_mob6_m", "loss_mob6_s", "MOB6 LogLoss", "v", "#9467bd",
            "loss_mob3_m", "loss_mob3_s", "MOB3 LogLoss", "p", "#8c564b",
            spec["title_loss"], "Binary Cross-Entropy Loss (10-Seed Mean ± Std)",
        ),
    ]

    line_handles: Dict[str, object] = {}
    opt_handle = None

    for ax, col_t_m, col_t_s, lbl_t, mk_t, clr_t, col_b_m, col_b_s, lbl_b, mk_b, clr_b, title, ylabel in panel_configs:
        yt_m, yt_s = np.asarray(df_plot[col_t_m], dtype=float), np.asarray(df_plot[col_t_s], dtype=float)
        yb_m, yb_s = np.asarray(df_plot[col_b_m], dtype=float), np.asarray(df_plot[col_b_s], dtype=float)

        lt, = ax.plot(x_indices, yt_m, marker=mk_t, color=clr_t, linewidth=1.8, markersize=7.5, label=lbl_t)
        ax.fill_between(x_indices, yt_m - yt_s, yt_m + yt_s, color=clr_t, alpha=0.30, edgecolor=clr_t, linewidth=0.8)

        lb, = ax.plot(x_indices, yb_m, marker=mk_b, color=clr_b, linewidth=1.8, markersize=7.5, label=lbl_b)
        ax.fill_between(x_indices, yb_m - yb_s, yb_m + yb_s, color=clr_b, alpha=0.30, edgecolor=clr_b, linewidth=0.8)

        line_handles[lbl_t] = lt
        line_handles[lbl_b] = lb

        if idx_opt is not None:
            h_opt = ax.axvline(x=idx_opt, color="#555555", linestyle="--", linewidth=1.8, alpha=0.85)
            if opt_handle is None:
                opt_handle = h_opt

        for x, y in zip(x_indices, yt_m):
            ax.annotate(
                f"{y:.4f}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center",
                fontsize=8.5, fontweight="bold", color=clr_t,
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.65),
            )
        for x, y in zip(x_indices, yb_m):
            ax.annotate(
                f"{y:.4f}", (x, y), textcoords="offset points", xytext=(0, -14), ha="center",
                fontsize=8.5, fontweight="bold", color=clr_b,
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.65),
            )

        ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
        ax.set_xlabel(spec["xlabel"], fontsize=10.5, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=10.5, fontweight="bold")
        ax.set_xticks(x_indices)
        ax.set_xticklabels(x_labels)
        y_min, y_max = _get_dynamic_limits(yb_m, yb_s, yt_m, yt_s, pad_ratio=0.22)
        ax.set_ylim(y_min, y_max)
        ax.grid(True, linestyle=":", alpha=0.6)

    legend_order = ["MOB3 AUC", "MOB6 AUC", "MOB3 KS", "MOB6 KS", "MOB3 LogLoss", "MOB6 LogLoss"]
    all_handles = [line_handles[k] for k in legend_order]
    all_labels = list(legend_order)
    if opt_handle is not None:
        all_handles.append(opt_handle)
        all_labels.append(spec["selected_label"])

    fig.legend(
        all_handles, all_labels, loc="upper center", bbox_to_anchor=(0.5, 1.05),
        ncol=len(all_handles), frameon=True, facecolor="white", framealpha=0.95, edgecolor="#cccccc", fontsize=9.5,
    )

    return _save_sensitivity_figure(plt, fig, spec["fig_stem"], out_dir, dataset, show_plots, "敏感性分析图", file_prefix=file_prefix)


def plot_orth_avg_sensitivity_figure(
    summary_df: pd.DataFrame,
    out_dir: str = ".",
    show_plots: bool = False,
    dataset: str = "lending_club",
    file_prefix: str = "",
) -> Tuple[str, str]:
    """
    绘制 λ_orth 双期均值 (每个 Seed 内先求 MOB3 与 MOB6 均值，再跨 10 Seeds 求 Mean ± Std)
    在 AUC / KS / LogLoss 三个指标上的敏感性折线图。
    """
    plt = _setup_matplotlib(show_plots)
    spec = SENSITIVITY_SPECS["orth"]
    param_col = spec["param_col"]
    df_plot = summary_df.sort_values(param_col).copy()

    for metric, src in [("auc", "auc"), ("ks", "ks"), ("loss", "loss")]:
        col_m, col_s = f"{metric}_avg_m", f"{metric}_avg_s"
        if col_m not in df_plot.columns or col_s not in df_plot.columns:
            df_plot[col_m] = 0.5 * (df_plot[f"{src}_mob3_m"] + df_plot[f"{src}_mob6_m"])
            df_plot[col_s] = 0.5 * (df_plot[f"{src}_mob3_s"] + df_plot[f"{src}_mob6_s"])

    param_vals = list(df_plot[param_col])
    x_indices = np.arange(len(param_vals))
    x_labels = [str(v) for v in param_vals]
    selected_val = spec["selected_val"]
    idx_opt = next((i for i, v in enumerate(param_vals) if abs(float(v) - float(selected_val)) < 1e-9), None)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=300)
    panel_configs = [
        (axes[0], "auc_avg_m", "auc_avg_s", "Mean AUC (MOB3 & MOB6)", "o", "#1f77b4",
         r"(a) Discrimination: Mean AUC vs. $\lambda_{\mathrm{orth}}$", "Mean AUC (10-Seed Mean ± Std)"),
        (axes[1], "ks_avg_m", "ks_avg_s", "Mean KS (MOB3 & MOB6)", "^", "#ff7f0e",
         r"(b) Separation: Mean KS vs. $\lambda_{\mathrm{orth}}$", "Mean KS (10-Seed Mean ± Std)"),
        (axes[2], "loss_avg_m", "loss_avg_s", "Mean LogLoss (MOB3 & MOB6)", "s", "#9467bd",
         r"(c) Calibration: Mean LogLoss vs. $\lambda_{\mathrm{orth}}$ (Lower is Better)", "Mean LogLoss (10-Seed Mean ± Std)"),
    ]

    all_handles = []
    all_labels = []
    opt_handle = None

    for ax, col_m, col_s, lbl, mk, clr, title, ylabel in panel_configs:
        y_m = np.asarray(df_plot[col_m], dtype=float)
        y_s = np.asarray(df_plot[col_s], dtype=float)

        line, = ax.plot(x_indices, y_m, marker=mk, color=clr, linewidth=1.8, markersize=7.5, label=lbl)
        ax.fill_between(x_indices, y_m - y_s, y_m + y_s, color=clr, alpha=0.30, edgecolor=clr, linewidth=0.8)
        all_handles.append(line)
        all_labels.append(lbl)

        if idx_opt is not None:
            h_opt = ax.axvline(x=idx_opt, color="#555555", linestyle="--", linewidth=1.8, alpha=0.85)
            if opt_handle is None:
                opt_handle = h_opt

        for x, y in zip(x_indices, y_m):
            ax.annotate(
                f"{y:.4f}", (x, y), textcoords="offset points", xytext=(0, 9), ha="center",
                fontsize=8.5, fontweight="bold", color=clr,
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.65),
            )

        ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
        ax.set_xlabel(spec["xlabel"], fontsize=10.5, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=10.5, fontweight="bold")
        ax.set_xticks(x_indices)
        ax.set_xticklabels(x_labels)
        y_min, y_max = _get_dynamic_limits(y_m, y_s, pad_ratio=0.25)
        ax.set_ylim(y_min, y_max)
        ax.grid(True, linestyle=":", alpha=0.6)

    if opt_handle is not None:
        all_handles.append(opt_handle)
        all_labels.append(spec["selected_label"])

    fig.legend(
        all_handles, all_labels, loc="upper center", bbox_to_anchor=(0.5, 1.05),
        ncol=len(all_handles), frameon=True, facecolor="white", framealpha=0.95, edgecolor="#cccccc", fontsize=9.5,
    )

    return _save_sensitivity_figure(plt, fig, "fig_orth_sensitivity_avg_10seeds", out_dir, dataset, show_plots, "正交敏感性双期均值图", file_prefix=file_prefix)


def plot_orth_cka_sensitivity_figure(
    summary_df: pd.DataFrame,
    out_dir: str = ".",
    show_plots: bool = False,
    dataset: str = "lending_club",
    file_prefix: str = "",
    eval_split: str = "valid",
) -> Tuple[str, str]:
    """
    绘制 λ_orth 与最终模型 Valid/Test CKA Loss 的折线图 (Mean ± Std 置信区间与误差棒)，
    并导出 600 DPI PNG 与矢量 PDF。
    """
    if "loss_orth_m" not in summary_df.columns or "loss_orth_s" not in summary_df.columns:
        raise KeyError("汇总表中缺少 loss_orth_m / loss_orth_s，请使用最新逻辑重跑 --sensitivity orth_cka。")

    plt = _setup_matplotlib(show_plots)
    spec = SENSITIVITY_SPECS["orth_cka"]
    param_col = spec["param_col"]
    df_plot = summary_df.sort_values(param_col).copy()

    param_vals = list(df_plot[param_col])
    x_indices = np.arange(len(param_vals))
    x_labels = [str(v) for v in param_vals]
    y_m = np.asarray(df_plot["loss_orth_m"], dtype=float)
    y_s = np.asarray(df_plot["loss_orth_s"], dtype=float)
    split_tag = "Test" if eval_split == "test" else "Valid"

    fig, ax = plt.subplots(1, 1, figsize=(6.8, 4.8), dpi=300)
    clr = "#1f77b4"
    ax.plot(x_indices, y_m, marker="o", color=clr, linewidth=2.2, markersize=8.5, label=f"{split_tag} CKA Loss (Mean ± Std)")
    ax.fill_between(x_indices, y_m - y_s, y_m + y_s, color=clr, alpha=0.25, edgecolor=clr, linewidth=0.8)
    ax.errorbar(x_indices, y_m, yerr=y_s, fmt="none", ecolor=clr, elinewidth=1.6, capsize=6, alpha=0.9)

    for x, y, s in zip(x_indices, y_m, y_s):
        ax.annotate(
            f"{y:.4f} ± {s:.4f}",
            (x, y + s),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=9.5,
            fontweight="bold",
            color=clr,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.75),
        )

    ax.set_title(rf"Subspace Orthogonality: {split_tag} CKA Loss vs. $\lambda_{{\mathrm{{orth}}}}$", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel(spec["xlabel"], fontsize=10.5, fontweight="bold")
    ax.set_ylabel(f"{split_tag} CKA Loss (10-Seed Mean ± Std)", fontsize=10.5, fontweight="bold")
    ax.set_xticks(x_indices)
    ax.set_xticklabels(x_labels)
    if len(x_indices) >= 2:
        ax.set_xlim(-0.35, len(x_indices) - 0.65)

    low = float(np.min(y_m - y_s))
    high = float(np.max(y_m + y_s))
    span = max(high - low, 1e-4)
    y_min = low - span * 0.20
    if np.min(y_m) >= 0.0:
        y_min = max(y_min, -span * 0.06)
    y_max = high + span * 0.30
    ax.set_ylim(y_min, y_max)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, edgecolor="#cccccc", fontsize=9.5)

    return _save_sensitivity_figure(plt, fig, spec["fig_stem"], out_dir, dataset, show_plots, "λ_orth vs. CKA_Loss 折线图", file_prefix=file_prefix)


def _dispatch_sensitivity_plots(
    mode: str,
    summary_df: pd.DataFrame,
    out_dir: str,
    show_plots: bool,
    dataset: str,
    file_prefix: str,
    eval_split: str,
) -> None:
    """根据敏感性分析模式分发对应的顶刊绘图函数。"""
    if mode == "orth_cka":
        plot_orth_cka_sensitivity_figure(
            summary_df, out_dir=out_dir, show_plots=show_plots, dataset=dataset, file_prefix=file_prefix, eval_split=eval_split
        )
        return
    plot_sensitivity_figure(mode, summary_df, out_dir=out_dir, show_plots=show_plots, dataset=dataset, file_prefix=file_prefix)
    if mode == "orth":
        plot_orth_avg_sensitivity_figure(summary_df, out_dir=out_dir, show_plots=show_plots, dataset=dataset, file_prefix=file_prefix)


def subsample_train_split(
    data: Dict[str, np.ndarray],
    frac: float,
    seed: int = 42,
    verbose: bool = True,
) -> Dict[str, np.ndarray]:
    """仅对训练集按 (MOB3, MOB6) 联合违约状态做分层抽样，验证集与测试集保持不变。"""
    if not (0.0 < frac <= 1.0):
        raise ValueError(f"subsample_frac 必须在 (0.0, 1.0] 范围内，当前传入: {frac}")
    if frac >= 1.0:
        return data

    from sklearn.model_selection import StratifiedShuffleSplit

    y3 = np.asarray(data["y_train_mob3"], dtype=np.int32)
    y6 = np.asarray(data["y_train_mob6"], dtype=np.int32)
    n_total = len(y6)
    strata = y3 * 2 + y6
    unique, counts = np.unique(strata, return_counts=True)
    n_target = int(round(n_total * frac))
    if np.min(counts) < 2 or n_target < len(unique):
        strata = y6
        unique, counts = np.unique(strata, return_counts=True)

    if len(unique) >= 2 and np.min(counts) >= 2 and n_target >= len(unique):
        splitter = StratifiedShuffleSplit(n_splits=1, train_size=frac, random_state=seed)
        train_idx, _ = next(splitter.split(np.zeros(n_total, dtype=np.int8), strata))
    else:
        rng = np.random.RandomState(seed)
        train_idx = rng.choice(n_total, size=max(1, n_target), replace=False)

    sub = dict(data)
    for key in ("X_train", "y_train_mob3", "y_train_mob6"):
        if key in sub:
            sub[key] = sub[key][train_idx]
    if verbose:
        print(
            f"✂️ [分层抽样] 训练集抽样 {frac * 100:.1f}%: "
            f"{n_total} -> {len(sub['X_train'])} 条 | "
            f"验证集({len(sub['X_valid'])}) 与 测试集({len(sub['X_test'])}) 保持不变"
        )
    return sub


def run_sensitivity_analysis(
    mode: str,
    param_values: List[float],
    seeds: List[int],
    epochs: int = 100,
    batch_size: int = 512,
    lr: float = 5e-4,
    weight_decay: float = 0.1,
    w_orth: float = 0.1,
    patience: int = 20,
    dropout_rate: float = 0.5,
    lr_schedule: str = "cosine",
    lr_min_ratio: float = 0.05,
    lr_decay_epochs: Optional[int] = None,
    eval_split: str = "valid",
    out_dir: str = ".",
    plot_only: bool = False,
    force_rerun: bool = False,
    show_plots: bool = False,
    dataset: str = "lending_club",
    data_path: Optional[str] = None,
    npz_path: Optional[str] = None,
    force_recompute_data: bool = False,
    subsample_frac: float = 1.0,
    compute_ece: bool = False,
) -> pd.DataFrame:
    """
    执行单组参数敏感性分析 (支持断点续跑 CSV 缓存、统计汇总与顶刊出图)。
    """
    if not (0.0 < subsample_frac <= 1.0):
        raise ValueError(f"subsample_frac 必须在 (0.0, 1.0] 范围内，当前传入: {subsample_frac}")
    ds = normalize_dataset_name(dataset)
    spec = SENSITIVITY_SPECS[mode]
    param_col = spec["param_col"]
    os.makedirs(out_dir, exist_ok=True)
    prefix = "" if ds == "lending_club" else f"{ds}_"
    frac_tag = "" if subsample_frac >= 1.0 else f"sub{subsample_frac:g}_"
    raw_path = os.path.join(out_dir, f"{prefix}{frac_tag}{spec['raw_csv']}")
    summary_path = os.path.join(out_dir, f"{prefix}{frac_tag}{spec['summary_csv']}")

    if plot_only:
        has_avg_summary = False
        has_orth_loss = False
        if os.path.exists(summary_path):
            cols = pd.read_csv(summary_path, nrows=1).columns
            has_avg_summary = "auc_avg_m" in cols
            has_orth_loss = "loss_orth_m" in cols

        need_reagg = (mode == "orth" and not has_avg_summary) or (mode == "orth_cka" and not has_orth_loss)
        if os.path.exists(summary_path) and (not need_reagg or not os.path.exists(raw_path)):
            print(f"📖 [plot-only] 载入汇总数据: {summary_path}")
            summary_df = _normalize_mob_columns(pd.read_csv(summary_path))
        elif os.path.exists(raw_path):
            print(f"📖 [plot-only] 从明细数据聚合生成汇总表: {raw_path}")
            df_raw = _normalize_mob_columns(pd.read_csv(raw_path))
            summary_df = aggregate_sensitivity_summary(df_raw, param_col, summary_path)
        else:
            if "fallback_data" not in spec:
                raise FileNotFoundError(f"未找到 {summary_path} 或 {raw_path}，请先运行 --sensitivity {mode} 生成实验结果后再绘图。")
            print(f"⚠️ 未找到 {summary_path} 或 {raw_path}，使用 plot_density.ipynb 内置基准汇总数据绘图...")
            summary_df = pd.DataFrame(spec["fallback_data"])
        _dispatch_sensitivity_plots(mode, summary_df, out_dir=out_dir, show_plots=show_plots, dataset=ds, file_prefix=frac_tag, eval_split=eval_split)
        return summary_df

    if force_rerun and os.path.exists(raw_path):
        os.remove(raw_path)
        print(f"🗑️ 已清理旧缓存 (--force-rerun): {raw_path}")

    if os.path.exists(raw_path):
        df_raw = pd.read_csv(raw_path)
        cast_fn = int if param_col in INT_PARAM_COLS else float
        finished_pairs = {(cast_fn(v), int(s)) for v, s in zip(df_raw[param_col], df_raw["seed"])}
        print(f"🔄 检测到实验缓存 ({raw_path}): 已完成 {len(finished_pairs)} / {len(param_values) * len(seeds)} 项，将断点续跑。")
    else:
        finished_pairs = set()

    total_runs = len(param_values) * len(seeds)
    current_run = len(finished_pairs)

    frac_desc = f", TrainFrac={subsample_frac:g}" if subsample_frac < 1.0 else ""
    print("\n" + "=" * 95)
    print(f"🚀 开始 {spec['name']} 敏感性评估 [{ds}] ({param_col} ∈ {param_values}, Seeds={seeds}, Eval={eval_split}{frac_desc}, 共 {total_runs} 轮)")
    print("=" * 95)

    # 仅在尚有未完成实验时加载数据并训练
    if current_run < total_runs:
        full_data = load_data(npz_path=npz_path, csv_path=data_path, force_recompute=force_recompute_data, dataset=ds)
        bin_edges_x_train = full_data["X_train"]
        data = subsample_train_split(full_data, subsample_frac)
        dev_data = to_device_arrays(data)
        bin_edges_cache: Dict[int, np.ndarray] = {}

        for val in param_values:
            cur_w_orth = float(val) if mode in ("orth", "orth_cka") else w_orth
            cur_n_bins = int(val) if mode == "bins" else 20
            cur_wd = float(val) if mode == "weight_decay" else weight_decay
            cur_batch_size = int(val) if mode == "batch_size" else batch_size
            if cur_n_bins not in bin_edges_cache:
                bin_edges_cache[cur_n_bins] = common.compute_bin_edges(bin_edges_x_train, n_bins=cur_n_bins)
            bin_edges = bin_edges_cache[cur_n_bins]
            ran_this_val = False

            for seed_idx, seed in enumerate(seeds, 1):
                key_val = int(val) if param_col in INT_PARAM_COLS else float(val)
                if (key_val, int(seed)) in finished_pairs:
                    continue

                ran_this_val = True
                current_run += 1
                print(f"\n[运行 {current_run}/{total_runs}] >> {param_col} = {key_val} | Seed = {seed} ({seed_idx}/{len(seeds)}) ...")
                test_metrics, net = train_single_seed_hard_monotonic(
                    seed=seed,
                    data=dev_data,
                    bin_edges=bin_edges,
                    epochs=epochs,
                    batch_size=cur_batch_size,
                    lr=lr,
                    weight_decay=cur_wd,
                    w_orth=cur_w_orth,
                    patience=patience,
                    dropout_rate=dropout_rate,
                    lr_schedule=lr_schedule,
                    lr_min_ratio=lr_min_ratio,
                    lr_decay_epochs=lr_decay_epochs,
                    verbose=False,
                    eval_test=(eval_split != "valid"),
                    compute_ece=compute_ece,
                )

                if eval_split == "valid":
                    eval_metrics = evaluate_hard(net, dev_data["X_valid"], data["y_valid_mob3"], data["y_valid_mob6"], compute_ece=compute_ece)
                else:
                    eval_metrics = test_metrics

                row = {
                    "auc_mob6": float(eval_metrics["auc_mob6"]),
                    "ks_mob6": float(eval_metrics["ks_mob6"]),
                    "logloss_mob6": float(eval_metrics["loss_mob6"]),
                    "auc_mob3": float(eval_metrics["auc_mob3"]),
                    "ks_mob3": float(eval_metrics["ks_mob3"]),
                    "logloss_mob3": float(eval_metrics["loss_mob3"]),
                    "loss_orth": float(eval_metrics["loss_orth"]),
                    "vr_pct": float(eval_metrics["vr_pct"]),
                    "n_violations": int(eval_metrics["violations_count"]),
                    "total_samples": int(eval_metrics["total_samples"]),
                    param_col: key_val,
                    "seed": int(seed),
                    "best_epoch": int(test_metrics["best_epoch"]),
                    "train_time_sec": round(float(test_metrics["train_time_sec"]), 1),
                }

                print(f"  ✓ 完成 (耗时 {row['train_time_sec']:.1f}s, Best Epoch {row['best_epoch']}, {eval_split}):")
                print(f"    - MOB6: AUC = {row['auc_mob6']:.4f}, KS = {row['ks_mob6']:.4f}, LogLoss = {row['logloss_mob6']:.5f}")
                print(f"    - MOB3: AUC = {row['auc_mob3']:.4f}, KS = {row['ks_mob3']:.4f}, LogLoss = {row['logloss_mob3']:.5f}")
                print(f"    - CKA Loss: {row['loss_orth']:.6f} | 违规率 VR: {row['vr_pct']:.2f}%")
                if compute_ece and "adaptive_ece_mob3" in eval_metrics:
                    print(
                        f"    - ECE (10-bin EqFreq, 未加权) | "
                        f"MOB3: Adaptive={eval_metrics['adaptive_ece_mob3']:.5f}, LowDecile={eval_metrics['lowest_decile_ece_mob3']:.5f} | "
                        f"MOB6: Adaptive={eval_metrics['adaptive_ece_mob6']:.5f}, LowDecile={eval_metrics['lowest_decile_ece_mob6']:.5f}"
                    )

                pd.DataFrame([row]).to_csv(
                    raw_path, mode="a", header=not os.path.exists(raw_path) or os.path.getsize(raw_path) == 0, index=False
                )
                finished_pairs.add((key_val, int(seed)))
                del net
                gc.collect()

            if ran_this_val and mode in ("bins", "weight_decay", "batch_size"):
                jax.clear_caches()
                gc.collect()

    df_all = pd.read_csv(raw_path)
    summary_df = aggregate_sensitivity_summary(df_all, param_col, summary_path)
    _dispatch_sensitivity_plots(mode, summary_df, out_dir=out_dir, show_plots=show_plots, dataset=ds, file_prefix=frac_tag, eval_split=eval_split)
    return summary_df


# ====================================================================
# 配对 Wilcoxon 符号秩检验 (HardMonotonicRiskNet vs. HistGBDT)
# ====================================================================

def _sig_stars(p_value: float) -> str:
    if np.isnan(p_value):
        return "N/A"
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return "ns"


def _prepare_paired_metric_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = _normalize_mob_columns(df.copy())
    if "auc_mob3" in out.columns and "auc_mob6" in out.columns:
        out["_avg_auc"] = 0.5 * (out["auc_mob3"] + out["auc_mob6"])
    if "ks_mob3" in out.columns and "ks_mob6" in out.columns:
        out["_avg_ks"] = 0.5 * (out["ks_mob3"] + out["ks_mob6"])
    if "loss_mob3" in out.columns and "loss_mob6" in out.columns:
        out["_avg_loss"] = 0.5 * (out["loss_mob3"] + out["loss_mob6"])
    return out


def compute_paired_wilcoxon_vs_gbdt(
    df_hard: pd.DataFrame,
    df_gbdt: pd.DataFrame,
) -> pd.DataFrame:
    """
    基于相同随机种子配对的多种子实验结果，计算 HardMonotonicRiskNet 相比 HistGBDT
    的配对 Wilcoxon 符号秩检验 (Paired Wilcoxon Signed-Rank Test)。
    """
    hard_prep = _prepare_paired_metric_frame(df_hard)
    gbdt_prep = _prepare_paired_metric_frame(df_gbdt)
    merged = pd.merge(hard_prep, gbdt_prep, on="seed", how="inner", suffixes=("_hard", "_gbdt"))
    if len(merged) == 0:
        raise ValueError("HardMonotonicRiskNet 与 HistGBDT 没有可配对的相同 seed 结果，无法执行配对 Wilcoxon 检验。")

    # (展示指标名, Hard列名, GBDT列名, higher_is_better)
    metric_specs = [
        ("MOB3 AUC", "auc_mob3", "auc_mob3", True),
        ("MOB3 KS", "ks_mob3", "ks_mob3", True),
        ("MOB3 LogLoss", "loss_mob3", "loss_mob3", False),
        ("MOB6 AUC (vs Raw)", "auc_mob6", "auc_mob6", True),
        ("MOB6 KS (vs Raw)", "ks_mob6", "ks_mob6", True),
        ("MOB6 LogLoss (vs Raw)", "loss_mob6", "loss_mob6", False),
        ("MOB6 AUC (vs Rectified)", "auc_mob6", "auc_mob6_rect", True),
        ("MOB6 KS (vs Rectified)", "ks_mob6", "ks_mob6_rect", True),
        ("MOB6 LogLoss (vs Rectified)", "loss_mob6", "loss_mob6_rect", False),
        ("Avg AUC (M3/M6)", "_avg_auc", "_avg_auc", True),
        ("Avg KS (M3/M6)", "_avg_ks", "_avg_ks", True),
        ("Avg LogLoss (M3/M6)", "_avg_loss", "_avg_loss", False),
        ("Violation Rate VR (%)", "vr_pct", "vr_pct", False),
        ("MOB3 Adaptive ECE", "adaptive_ece_mob3", "adaptive_ece_mob3", False),
        ("MOB3 Lowest-Decile ECE", "lowest_decile_ece_mob3", "lowest_decile_ece_mob3", False),
        ("MOB6 Adaptive ECE (vs Raw)", "adaptive_ece_mob6", "adaptive_ece_mob6", False),
        ("MOB6 Lowest-Decile ECE (vs Raw)", "lowest_decile_ece_mob6", "lowest_decile_ece_mob6", False),
        ("MOB6 Adaptive ECE (vs Rectified)", "adaptive_ece_mob6", "adaptive_ece_mob6_rect", False),
        ("MOB6 Lowest-Decile ECE (vs Rectified)", "lowest_decile_ece_mob6", "lowest_decile_ece_mob6_rect", False),
    ]

    rows = []
    n_pairs = len(merged)
    for label, col_hard, col_gbdt, higher_is_better in metric_specs:
        h_col = f"{col_hard}_hard" if f"{col_hard}_hard" in merged.columns else col_hard
        g_col = f"{col_gbdt}_gbdt" if f"{col_gbdt}_gbdt" in merged.columns else col_gbdt
        if h_col not in merged.columns or g_col not in merged.columns:
            continue

        x_hard = merged[h_col].to_numpy(dtype=np.float64)
        x_gbdt = merged[g_col].to_numpy(dtype=np.float64)
        diffs = x_hard - x_gbdt  # Hard - GBDT

        hard_mean = float(np.mean(x_hard))
        hard_std = float(np.std(x_hard, ddof=1)) if n_pairs > 1 else 0.0
        gbdt_mean = float(np.mean(x_gbdt))
        gbdt_std = float(np.std(x_gbdt, ddof=1)) if n_pairs > 1 else 0.0
        mean_diff = float(np.mean(diffs))

        if higher_is_better:
            wins = int(np.sum(diffs > 1e-12))
            losses = int(np.sum(diffs < -1e-12))
            one_sided_alt = "greater"
        else:
            wins = int(np.sum(diffs < -1e-12))
            losses = int(np.sum(diffs > 1e-12))
            one_sided_alt = "less"
        ties = int(n_pairs - wins - losses)

        if n_pairs < 2:
            w_stat, p_two, p_one = np.nan, np.nan, np.nan
        elif np.all(np.abs(diffs) <= 1e-12):
            w_stat, p_two, p_one = 0.0, 1.0, 0.5
        else:
            res_two = wilcoxon(x_hard, x_gbdt, zero_method="wilcox", alternative="two-sided")
            res_one = wilcoxon(x_hard, x_gbdt, zero_method="wilcox", alternative=one_sided_alt)
            w_stat = float(res_two.statistic)
            p_two = float(res_two.pvalue)
            p_one = float(res_one.pvalue)

        rows.append({
            "metric": label,
            "direction": "higher_better" if higher_is_better else "lower_better",
            "n_pairs": n_pairs,
            "hard_mean": hard_mean,
            "hard_std": hard_std,
            "gbdt_mean": gbdt_mean,
            "gbdt_std": gbdt_std,
            "mean_diff_hard_minus_gbdt": mean_diff,
            "wins": wins,
            "ties": ties,
            "losses": losses,
            "wilcoxon_W": w_stat,
            "p_two_sided": p_two,
            "p_one_sided": p_one,
            "sig_two_sided": _sig_stars(p_two),
            "sig_one_sided": _sig_stars(p_one),
        })

    return pd.DataFrame(rows)


def print_and_save_wilcoxon_vs_gbdt(
    df_hard: pd.DataFrame,
    df_gbdt: pd.DataFrame,
    dataset: str = "lending_club",
    out_dir: str = ".",
) -> pd.DataFrame:
    """
    打印并保存 HardMonotonicRiskNet 相比 HistGBDT 的配对 Wilcoxon 符号秩检验结果表。
    """
    ds = normalize_dataset_name(dataset)
    df_test = compute_paired_wilcoxon_vs_gbdt(df_hard, df_gbdt)
    n_pairs = int(df_test["n_pairs"].iloc[0]) if len(df_test) > 0 else 0

    disp_rows = []
    for _, r in df_test.iterrows():
        is_fine = ("LogLoss" in r["metric"]) or ("ECE" in r["metric"])
        is_vr = "VR" in r["metric"]
        fmt = ".5f" if is_fine else (".2f" if is_vr else ".4f")
        disp_rows.append({
            "Metric": r["metric"],
            "HardMonotonicRiskNet": f"{r['hard_mean']:{fmt}} ± {r['hard_std']:{fmt}}",
            "HistGBDT": f"{r['gbdt_mean']:{fmt}} ± {r['gbdt_std']:{fmt}}",
            "Diff (Hard-GBDT)": f"{r['mean_diff_hard_minus_gbdt']:+{fmt}}",
            "W/T/L": f"{int(r['wins'])}/{int(r['ties'])}/{int(r['losses'])}",
            "W-stat": "N/A" if np.isnan(r["wilcoxon_W"]) else f"{r['wilcoxon_W']:.1f}",
            "p (2-sided)": "N/A" if np.isnan(r["p_two_sided"]) else f"{r['p_two_sided']:.6f} ({r['sig_two_sided']})",
            "p (1-sided)": "N/A" if np.isnan(r["p_one_sided"]) else f"{r['p_one_sided']:.6f} ({r['sig_one_sided']})",
        })

    df_disp = pd.DataFrame(disp_rows)
    print("\n" + "=" * 122)
    print(f"📐 【配对 Wilcoxon 符号秩检验 (Paired Wilcoxon Signed-Rank Test)】: HardMonotonicRiskNet vs. HistGBDT [{ds}] (n={n_pairs} Seeds)")
    print("=" * 122)
    print(df_disp.to_string(index=False))
    print("-" * 122)
    print("  注: W/T/L 表示按指标优化方向 HardMonotonicRiskNet 相对 HistGBDT 的 Win / Tie / Loss 种子数；")
    print("      显著性标记: *** p < 0.001, ** p < 0.01, * p < 0.05, ns p >= 0.05 (n=10 时双侧检验最小精确 p 值为 2/2^10 = 0.001953)。")
    print("=" * 122)

    os.makedirs(out_dir, exist_ok=True)
    prefix = "" if ds == "lending_club" else f"{ds}_"
    csv_path = os.path.join(out_dir, f"{prefix}wilcoxon_hard_vs_gbdt.csv")
    df_test.to_csv(csv_path, index=False)
    print(f"💾 配对 Wilcoxon 检验明细已保存至: {csv_path}\n")
    return df_test


# ====================================================================
# 模型效率基准评测模块 (Trainable Params / Training Time per Epoch / P99 Latency)
# ====================================================================

PROFILE_MODEL_ALIASES = {
    "hard_monotonic": "HardMonotonicRiskNet",
    "HardMonotonicRiskNet": "HardMonotonicRiskNet",
    "base_mtl": "BaseMTL",
    "BaseMTL": "BaseMTL",
    "mlp_stl": "MLP_STL",
    "MLP_STL": "MLP_STL",
    "hist_gbdt": "HistGBDT",
    "HistGBDT": "HistGBDT",
    "nnet_survival": "NnetSurvival",
    "NnetSurvival": "NnetSurvival",
    "tabm": "TabMDualTargetNet",
    "TabMDualTargetNet": "TabMDualTargetNet",
    "ple_mtl": "PLE_MTL",
    "PLE_MTL": "PLE_MTL",
}

DEFAULT_PROFILE_MODELS = [
    "HistGBDT",
    "MLP_STL",
    "BaseMTL",
    "PLE_MTL",
    "NnetSurvival",
    "TabMDualTargetNet",
    "HardMonotonicRiskNet",
]


def count_trainable_params(net_or_nets) -> int:
    """统计 Flax NNX 模型 (或双模型元组) 的可训练参数总量 (仅统计 nnx.Param)。"""
    nets = net_or_nets if isinstance(net_or_nets, (list, tuple)) else [net_or_nets]
    total = 0
    for net in nets:
        params_state = nnx.state(net, nnx.Param)
        for leaf in jax.tree_util.tree_leaves(params_state):
            total += int(np.prod(leaf.shape))
    return total


@nnx.jit
def _infer_single_hard(net: model.HardMonotonicRiskNet, x1: jax.Array):
    out = net(x1, training=False)
    return out["pred_st"], out["pred_lt"]


@nnx.jit
def _infer_single_surv(net: model.NnetSurvival, x1: jax.Array):
    _, _, p3, p6 = net(x1, training=False)
    return p3, p6


@nnx.jit
def _infer_single_stl(net3: model.HybridCreditModel_STL, net6: model.HybridCreditModel_STL, x1: jax.Array):
    p3 = jax.nn.sigmoid(net3(x1, training=False)).squeeze(-1)
    p6 = jax.nn.sigmoid(net6(x1, training=False)).squeeze(-1)
    return p3, p6


def _measure_single_request_p99_ms(
    infer_fn,
    X_test: np.ndarray,
    n_warmup: int = 50,
    n_requests: int = 500,
    seed: int = 42,
) -> float:
    """测量单请求 (batch_size=1) 端到端推理 P99 延迟 (ms)。"""
    n_total = len(X_test)
    if n_total == 0:
        raise ValueError("测试集为空，无法测量推理延迟")
    rng = np.random.RandomState(seed)
    total_calls = n_warmup + n_requests
    indices = rng.choice(n_total, size=total_calls, replace=(total_calls > n_total))
    requests = [np.asarray(X_test[i:i + 1], dtype=np.float32) for i in indices]

    for x1 in requests[:n_warmup]:
        infer_fn(x1)

    latencies_ms = []
    for x1 in requests[n_warmup:]:
        t0 = time.perf_counter()
        infer_fn(x1)
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)
    return float(np.percentile(latencies_ms, 99))


def _measure_nn_epoch_time_s(
    run_epoch_fn,
    n_timed_epochs: int = 5,
    n_warmup_epochs: int = 1,
) -> float:
    """运行 JIT 预热轮次后，测量稳态单 Epoch 平均训练耗时 (s)。"""
    for _ in range(n_warmup_epochs):
        last_val = run_epoch_fn()
        jax.block_until_ready(last_val)

    t0 = time.perf_counter()
    for _ in range(n_timed_epochs):
        last_val = run_epoch_fn()
        jax.block_until_ready(last_val)
    elapsed = time.perf_counter() - t0
    return float(elapsed / max(n_timed_epochs, 1))


def _profile_single_model(
    canonical_name: str,
    data: Dict[str, np.ndarray],
    dev_data: Dict[str, jax.Array],
    bin_edges: np.ndarray,
    seed: int = 42,
    batch_size: int = 512,
    lr: float = 5e-4,
    weight_decay: float = 0.1,
    w_orth: float = 0.5,
    w_reg: float = 5.0,
    dropout_rate: float = 0.5,
    lr_schedule: str = "constant",
    lr_min_ratio: float = 0.05,
    lr_decay_epochs: Optional[int] = None,
    profile_epochs: int = 5,
    profile_requests: int = 500,
    dataset: str = "lending_club",
) -> Dict[str, object]:
    """评测单个模型的 Trainable Params、Training Time / Epoch (s) 与 Single-Request P99 Latency (ms)。"""
    X_tr = dev_data["X_train"]
    y3_tr = dev_data["y_train_mob3"]
    y6_tr = dev_data["y_train_mob6"]
    X_test = data["X_test"]
    n_samples = len(X_tr)
    n_features = X_tr.shape[1]
    total_sched_epochs = max(profile_epochs + 1, 1)

    if canonical_name == "HistGBDT":
        train_mod.load_saved_hgbdt_params(dataset=dataset, verbose=False)
        res, (m3, m6) = train_mod.train_single_seed_hist_gbdt(seed=seed, data=data, verbose=False)
        fit_total_s = float(res["train_time_sec"])
        n_iters = max(int(res.get("iter_mob3", 1)), int(res.get("iter_mob6", 1)), 1)
        p99_ms = _measure_single_request_p99_ms(
            lambda x1: (float(m3.predict_proba(x1)[0, 1]), float(m6.predict_proba(x1)[0, 1])),
            X_test,
            n_requests=profile_requests,
            seed=seed,
        )
        return {
            "Model": canonical_name,
            "Trainable Params": "N/A (Trees)",
            "Training Time / Epoch (s)": f"N/A ({fit_total_s:.2f}s total)",
            "Single-Request P99 Latency (ms)": f"{p99_ms:.4f}",
            "trainable_params": None,
            "train_time_per_epoch_s": None,
            "fit_total_s": fit_total_s,
            "hist_gbdt_max_iters": n_iters,
            "p99_latency_ms": p99_ms,
        }

    np.random.seed(seed)
    rngs = nnx.Rngs(seed)

    if canonical_name == "HardMonotonicRiskNet":
        net = model.HardMonotonicRiskNet(
            rngs=rngs, num_static_features=n_features, bin_edges=bin_edges,
            static_hidden=128, dropout_rate=dropout_rate,
        )
        opt = train_mod._build_adamw_optimizer(
            net, n_samples, batch_size, total_sched_epochs, lr, weight_decay,
            lr_schedule=lr_schedule, lr_min_ratio=lr_min_ratio, lr_decay_epochs=lr_decay_epochs,
        )
        weights = {"w_orth": w_orth}

        def step_batch(x, y3, y6):
            loss, _ = train_mod.train_step_hard(net, opt, x, y3, y6, weights)
            return loss

        def infer_single(x1):
            p3, p6 = _infer_single_hard(net, jnp.asarray(x1, dtype=jnp.float32))
            return float(p3[0]), float(p6[0])

    elif canonical_name == "BaseMTL":
        net = model.BaseMTL(
            rngs=rngs, num_static_features=n_features,
            shared_hidden=128, head_hidden=64, dropout_rate=dropout_rate,
        )
        opt = train_mod._build_adamw_optimizer(
            net, n_samples, batch_size, total_sched_epochs, lr, weight_decay,
            lr_schedule=lr_schedule, lr_min_ratio=lr_min_ratio, lr_decay_epochs=lr_decay_epochs,
        )
        step_batch = lambda x, y3, y6: train_mod.train_step_base_mtl(net, opt, x, y3, y6, w_reg=w_reg)

        def infer_single(x1):
            p3, p6 = train_mod.eval_forward_base_mtl(net, jnp.asarray(x1, dtype=jnp.float32))
            return float(p3[0]), float(p6[0])

    elif canonical_name == "PLE_MTL":
        net = model.PLE_MTL(
            rngs=rngs, num_static_features=n_features, expert_hidden=128, head_hidden=64,
            num_task1_experts=2, num_task2_experts=2, num_shared_experts=2, num_layers=1,
            dropout_rate=dropout_rate,
        )
        opt = train_mod._build_adamw_optimizer(
            net, n_samples, batch_size, total_sched_epochs, lr, weight_decay,
            lr_schedule=lr_schedule, lr_min_ratio=lr_min_ratio, lr_decay_epochs=lr_decay_epochs,
        )
        step_batch = lambda x, y3, y6: train_mod.train_step_ple(net, opt, x, y3, y6, lambda_mono=0.0)

        def infer_single(x1):
            p3, p6 = train_mod.eval_forward_ple(net, jnp.asarray(x1, dtype=jnp.float32))
            return float(p3[0]), float(p6[0])

    elif canonical_name == "NnetSurvival":
        net = model.NnetSurvival(
            rngs=rngs, num_static_features=n_features,
            shared_hidden=128, head_hidden=64, dropout_rate=dropout_rate,
        )
        opt = train_mod._build_adamw_optimizer(
            net, n_samples, batch_size, total_sched_epochs, lr, weight_decay,
            lr_schedule=lr_schedule, lr_min_ratio=lr_min_ratio, lr_decay_epochs=lr_decay_epochs,
        )
        step_batch = lambda x, y3, y6: train_mod.train_step_surv(net, opt, x, y3, y6)

        def infer_single(x1):
            p3, p6 = _infer_single_surv(net, jnp.asarray(x1, dtype=jnp.float32))
            return float(p3[0]), float(p6[0])

    elif canonical_name == "TabMDualTargetNet":
        net = model.TabMDualTargetNet(
            rngs=rngs, num_features=n_features, d_hidden=128, n_layers=3, k=16,
            dropout_rate=dropout_rate, bin_edges=bin_edges,
        )
        opt = train_mod._build_adamw_optimizer(
            net, n_samples, batch_size, total_sched_epochs, lr, weight_decay,
            lr_schedule=lr_schedule, lr_min_ratio=lr_min_ratio, lr_decay_epochs=lr_decay_epochs,
        )
        step_batch = lambda x, y3, y6: train_mod.train_step_tabm(net, opt, x, y3, y6, w_reg=w_reg)

        def infer_single(x1):
            p3, p6 = train_mod.eval_forward_tabm(net, jnp.asarray(x1, dtype=jnp.float32))
            return float(p3[0]), float(p6[0])

    elif canonical_name == "MLP_STL":
        net3 = model.HybridCreditModel_STL(rngs=nnx.Rngs(seed), num_static_features=n_features, embed_hidden=128, dropout_rate=dropout_rate)
        net6 = model.HybridCreditModel_STL(rngs=nnx.Rngs(seed + 1), num_static_features=n_features, embed_hidden=128, dropout_rate=dropout_rate)
        opt3 = train_mod._build_adamw_optimizer(
            net3, n_samples, batch_size, total_sched_epochs, lr, weight_decay,
            lr_schedule=lr_schedule, lr_min_ratio=lr_min_ratio, lr_decay_epochs=lr_decay_epochs,
        )
        opt6 = train_mod._build_adamw_optimizer(
            net6, n_samples, batch_size, total_sched_epochs, lr, weight_decay,
            lr_schedule=lr_schedule, lr_min_ratio=lr_min_ratio, lr_decay_epochs=lr_decay_epochs,
        )
        net = (net3, net6)

        def step_batch(x, y3, y6):
            l3 = train_mod.train_step_stl_weighted(net3, opt3, x, y3, pos_weight=1.0)
            l6 = train_mod.train_step_stl_weighted(net6, opt6, x, y6, pos_weight=1.0)
            return l3 + l6

        def infer_single(x1):
            p3, p6 = _infer_single_stl(net3, net6, jnp.asarray(x1, dtype=jnp.float32))
            return float(p3[0]), float(p6[0])

    else:
        raise ValueError(f"未知模型名称: {canonical_name}")

    n_params = count_trainable_params(net)

    def run_one_epoch():
        perm = np.random.permutation(n_samples)
        Xs, y3s, y6s = train_mod._shuffle_epoch_arrays(perm, X_tr, y3_tr, y6_tr)
        last_loss = jnp.float32(0.0)
        for s in range(0, n_samples, batch_size):
            e = min(s + batch_size, n_samples)
            last_loss = step_batch(Xs[s:e], y3s[s:e], y6s[s:e])
        return last_loss

    epoch_s = _measure_nn_epoch_time_s(run_one_epoch, n_timed_epochs=profile_epochs, n_warmup_epochs=1)
    p99_ms = _measure_single_request_p99_ms(infer_single, X_test, n_requests=profile_requests, seed=seed)

    del net
    jax.clear_caches()
    gc.collect()

    return {
        "Model": canonical_name,
        "Trainable Params": f"{n_params:,}",
        "Training Time / Epoch (s)": f"{epoch_s:.4f}",
        "Single-Request P99 Latency (ms)": f"{p99_ms:.4f}",
        "trainable_params": n_params,
        "train_time_per_epoch_s": epoch_s,
        "fit_total_s": None,
        "hist_gbdt_max_iters": None,
        "p99_latency_ms": p99_ms,
    }


def run_efficiency_profile(
    model_names: Optional[List[str]] = None,
    dataset: str = "lending_club",
    data: Optional[Dict[str, np.ndarray]] = None,
    seed: int = 42,
    batch_size: int = 512,
    lr: float = 5e-4,
    weight_decay: float = 0.1,
    w_orth: float = 0.5,
    w_reg: float = 5.0,
    dropout_rate: float = 0.5,
    lr_schedule: str = "constant",
    lr_min_ratio: float = 0.05,
    lr_decay_epochs: Optional[int] = None,
    profile_epochs: int = 5,
    profile_requests: int = 500,
    out_dir: str = ".",
) -> pd.DataFrame:
    """
    模型效率基准评测入口: 统计并输出
    Model | Trainable Params | Training Time / Epoch (s) | Single-Request P99 Latency (ms)
    """
    ds = normalize_dataset_name(dataset)
    if data is None:
        data = load_data(dataset=ds)
    dev_data = to_device_arrays(data)
    bin_edges = common.compute_bin_edges(data["X_train"], n_bins=20)

    if model_names is None:
        targets = list(DEFAULT_PROFILE_MODELS)
    else:
        targets = []
        for m in model_names:
            c = PROFILE_MODEL_ALIASES.get(m.strip(), m.strip())
            if c not in targets:
                targets.append(c)

    print("\n" + "=" * 100)
    print(f"⏱️ 启动模型参数量与计算效率评测 [{ds}] (Device={jax.devices()}, Epochs={profile_epochs}, Requests={profile_requests})")
    print("=" * 100)

    records = []
    for idx, m_name in enumerate(targets, 1):
        print(f"  [{idx}/{len(targets)}] 正在评测 {m_name} ...")
        rec = _profile_single_model(
            canonical_name=m_name,
            data=data,
            dev_data=dev_data,
            bin_edges=bin_edges,
            seed=seed,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            w_orth=w_orth,
            w_reg=w_reg,
            dropout_rate=dropout_rate,
            lr_schedule=lr_schedule,
            lr_min_ratio=lr_min_ratio,
            lr_decay_epochs=lr_decay_epochs,
            profile_epochs=profile_epochs,
            profile_requests=profile_requests,
            dataset=ds,
        )
        records.append(rec)

    df_raw = pd.DataFrame(records)
    display_cols = [
        "Model",
        "Trainable Params",
        "Training Time / Epoch (s)",
        "Single-Request P99 Latency (ms)",
    ]
    df_disp = df_raw[display_cols]

    print("\n" + "=" * 100)
    print("⚡ 【模型参数量、训练速度与单请求 P99 推理延迟汇总表】")
    print("=" * 100)
    print(df_disp.to_string(index=False))
    print("-" * 100)
    print("  注: 神经网络均包含 1 轮 JIT 编译预热，统计随后稳态 Epoch 均值；MLP_STL / HistGBDT 为 MOB3+MOB6 双模型合计；")
    print("      Single-Request P99 Latency 为 batch_size=1 单样本请求经 50 次预热后测量所得第 99 百分位延迟。")
    print("=" * 100)

    os.makedirs(out_dir, exist_ok=True)
    prefix = "" if ds == "lending_club" else f"{ds}_"
    csv_path = os.path.join(out_dir, f"{prefix}efficiency_profile.csv")
    df_raw.to_csv(csv_path, index=False)
    print(f"💾 效率评测明细已保存至: {csv_path}\n")
    return df_disp


# ====================================================================
# 主程序入口 (支持单模型测试、全模型 Benchmark 与 Case 归因)
# ====================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="信贷风控双目标跨期预测模型基准系统 (HardMonotonicRiskNet & Baselines)")
    parser.add_argument(
        "--model", "-m",
        type=str,
        default="hard_monotonic",
        choices=[
            "hard_monotonic", "HardMonotonicRiskNet",
            "base_mtl", "BaseMTL",
            "mlp_stl", "MLP_STL",
            "hist_gbdt", "HistGBDT",
            "nnet_survival", "NnetSurvival",
            "tabm", "TabMDualTargetNet",
            "ple_mtl", "PLE_MTL",
            "all"
        ],
        help="指定评估的模型名称，或选择 'all' 执行完整全模型 Benchmark 对比"
    )
    parser.add_argument(
        "--dataset", "-d",
        type=str,
        default="lending_club",
        choices=["lending_club", "lc", "business", "biz"],
        help="选择运行的数据集: 'lending_club' (默认公开数据集) 或 'business' (商业信贷数据集，整合自 read_business_data.ipynb)"
    )
    parser.add_argument(
        "--data-path", type=str, default=None,
        help="可选: 自定义原始数据路径 (Lending Club 为单 CSV 文件；business 为分片目录或 glob 模式，如 '/path/part-*.csv')"
    )
    parser.add_argument(
        "--npz-path", type=str, default=None,
        help="可选: 自定义预处理 NPZ 缓存路径 (默认按数据集自动选择 lending_club_train_val_test.npz / business_train_val_test.npz)"
    )
    parser.add_argument(
        "--force-recompute-data", action="store_true",
        help="强制忽略已有 NPZ 缓存，从原始 CSV 重新执行特征工程并覆盖保存缓存"
    )
    parser.add_argument(
        "--seeds", "-s",
        type=str,
        default="42,100,2024,777,999,200,300,400,500,600",
        help="随机种子列表，使用逗号分隔，如 '42,100' 或默认全部 10 种子"
    )
    parser.add_argument("--epochs", type=int, default=100, help="训练轮数 (默认 100)")
    parser.add_argument("--batch-size", type=int, default=512, help="训练批次大小 (默认 512)")
    parser.add_argument("--patience", type=int, default=20, help="早停容忍轮数 (默认 20)")
    parser.add_argument("--skip-attribution", action="store_true", help="跳过两级可解释性归因分析")
    parser.add_argument(
        "--wilcoxon", action="store_true",
        help="执行 HardMonotonicRiskNet 相比 HistGBDT 的多种子配对 Wilcoxon 符号秩检验 (运行 --model all 时自动包含)"
    )
    parser.add_argument(
        "--ece", "--eval-ece",
        action="store_true",
        help="开启校准度评估: 额外计算 10-bin equal-frequency Adaptive ECE 与 lowest-risk decile ECE (未加权)"
    )
    parser.add_argument(
        "--profile", "--efficiency",
        action="store_true",
        help="运行模型效率评测模块: 输出 Model | Trainable Params | Training Time / Epoch (s) | Single-Request P99 Latency (ms)"
    )
    parser.add_argument(
        "--profile-epochs", type=int, default=5,
        help="效率评测用于统计 Training Time / Epoch (s) 的稳态训练轮数 (不含 1 轮 JIT 预热，默认 5)"
    )
    parser.add_argument(
        "--profile-requests", type=int, default=500,
        help="效率评测用于统计 Single-Request P99 Latency (ms) 的单样本请求数 (默认 500)"
    )
    parser.add_argument(
        "--ig-steps", type=int, default=50,
        help="Integrated Gradients 复合梯形积分步数 m (默认 300，保障完备性误差 < 1%%)"
    )
    parser.add_argument(
        "--w-reg", "--w_reg",
        type=float,
        default=5.0,
        help="BaseMTL (及相关软单调正则基线) 的跨期违约倒挂惩罚项损失权重 (默认 5.0，对齐 read_lend.ipynb)"
    )
    parser.add_argument(
        "--weight-decay", "--weight_decay",
        type=float,
        default=0.1,
        help="AdamW 权重衰减系数 weight_decay (默认不传时沿用各模型内置默认: HardMonotonicRiskNet=0.5 / 基线=0.1 / 敏感性分析=0.1)"
    )
    parser.add_argument(
        "--w-orth", "--w_orth",
        type=float,
        default=0.5,
        help="HardMonotonicRiskNet 正交解耦损失权重 w_orth (默认不传时沿用内置默认: 主实验=2.0 / 敏感性分析=0.1)"
    )
    parser.add_argument(
        "--dropout", "--dropout-rate", "--dropout_rate", "--drop-out", "--drop_out",
        dest="dropout_rate",
        type=float,
        default=0.5,
        help="神经网络 Dropout 失活概率 dropout_rate，范围 [0.0, 1.0) (默认 0.5)"
    )
    parser.add_argument(
        "--lr-schedule", "--lr_schedule",
        type=str,
        default="constant",
        choices=["cosine", "constant"],
        help="学习率调度策略: 'cosine' (余弦退火, 默认) 或 'constant' (恒定学习率)"
    )
    parser.add_argument(
        "--lr-min-ratio", "--lr_min_ratio",
        type=float,
        default=0.05,
        help="Cosine 学习率退火终值比例 lr_min / lr_init (默认 0.05，即从 5e-4 衰减至 2.5e-5)"
    )
    parser.add_argument(
        "--lr-decay-epochs", "--lr_decay_epochs",
        type=int,
        default=None,
        help="Cosine 学习率衰减周期轮数 (默认不传时等于 --epochs；例如配合 --epochs 100 可设为 40 加速后半程精修)"
    )

    # ---- HistGBDT 专用自动化调参参数 ----
    parser.add_argument(
        "--tune-hgbdt", action="store_true",
        help="执行 HistGBDT 随机搜索超参数调优 (RandomizedSearchCV + 外部验证集早停截断)"
    )
    parser.add_argument(
        "--tune-task", type=str, default="both", choices=["both", "mob3", "mob6"],
        help="HistGBDT 超参数调优目标期别: 'both' (默认同时调优 MOB3 与 MOB6), 'mob3', 'mob6'"
    )
    parser.add_argument(
        "--tune-n-iter", type=int, default=100,
        help="HistGBDT 随机搜索候选超参采样次数 (默认 100，严格对齐 read_lend.ipynb)"
    )
    parser.add_argument(
        "--tune-n-jobs", type=int, default=-1,
        help="HistGBDT 并行调优 CPU 核心数 (默认 -1 使用全核并行)"
    )

    # ---- 参数敏感性分析与顶刊绘图 (对应 plot_density.ipynb) ----
    parser.add_argument(
        "--sensitivity", type=str, default=None, choices=["orth", "orth_cka", "cka", "bins", "weight_decay", "wd", "batch_size", "bs", "both", "all"],
        help="执行参数敏感性分析与顶刊绘图: 'orth' (λ_orth), 'orth_cka'/'cka' (λ_orth vs CKA_Loss), 'bins' (T), 'weight_decay'/'wd', 'batch_size'/'bs', 'both' (orth+bins), 'all' (全部四项)"
    )
    

    parser.add_argument(
        "--w-orth-list", type=str, default="0.0,0.05,0.1,0.15,0.3,0.5,1,2,5,20",
        help="λ_orth 敏感性测试候选列表，逗号分隔 (默认 '0.0,0.05,0.1,0.15,0.3,0.5,1,2,5,20')"
    )
    parser.add_argument(
        "--w-orth-cka-list", type=str, default="0.0,0.1",
        help="λ_orth vs CKA_Loss 对比图候选列表，逗号分隔 (默认 '0.0,0.1')"
    )
    parser.add_argument(
        "--n-bins-list", type=str, default="4,8,12,16,20,24,28,32,36,40",
        help="PLE 分箱数 n_bins 敏感性测试候选列表，逗号分隔 (默认 '4,8,12,16,20,24,28,32,36,40')"
    )
    parser.add_argument(
        "--weight-decay-list", type=str, default="0.0,0.001,0.005,0.01,0.05,0.1,0.2,0.5,1.0,2.0",
        help="AdamW weight_decay 敏感性测试 10 点候选列表，逗号分隔 (默认 '0.0,0.001,0.005,0.01,0.05,0.1,0.2,0.5,1.0,2.0')"
    )
    parser.add_argument(
        "--batch-size-list", type=str, default="64,128,256,512,1024,2048",
        help="batch_size 敏感性测试 10 点候选列表，逗号分隔 (默认 '64,128,256,512,1024,2048')"
    )
    parser.add_argument(
        "--sensitivity-split", type=str, default="valid", choices=["valid", "test"],
        help="敏感性分析评估数据集切分: 'valid' (默认，对齐 plot_density.ipynb) 或 'test'"
    )
    parser.add_argument(
        "--sensitivity-out-dir", type=str, default=".",
        help="敏感性分析 CSV 与图像输出目录 (默认当前目录 '.')"
    )
    parser.add_argument(
        "--subsample-frac", type=float, default=1.0,
        help="仅对训练集执行分层抽样的比例 (0, 1.0]，验证集与测试集保持不变 (默认 1.0 全量)"
    )
    parser.add_argument(
        "--plot-only", action="store_true",
        help="仅读取已有敏感性汇总 CSV 绘制并导出高清图像 (PNG/PDF)，不重新训练"
    )
    parser.add_argument(
        "--force-rerun", action="store_true",
        help="忽略已有断点缓存 CSV，强制从头重新运行敏感性训练"
    )
    parser.add_argument(
        "--show-plots", action="store_true",
        help="绘图保存后弹窗显示图像 (默认仅静默保存 PNG/PDF，避免阻塞命令行)"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if not (0.0 <= args.dropout_rate < 1.0):
        raise ValueError(f"dropout_rate 必须在 [0.0, 1.0) 范围内，当前传入: {args.dropout_rate}")
    if not (0.0 <= args.lr_min_ratio <= 1.0):
        raise ValueError(f"lr_min_ratio 必须在 [0.0, 1.0] 范围内，当前传入: {args.lr_min_ratio}")
    dataset_name = normalize_dataset_name(args.dataset)
    seed_list = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    # 若指定了自定义原始路径 / NPZ 路径、强制重算或非敏感性模式下使用训练集抽样，先显式加载/处理数据
    preloaded_data = None
    if args.data_path is not None or args.npz_path is not None or args.force_recompute_data or (args.sensitivity is None and args.subsample_frac < 1.0):
        preloaded_data = load_data(
            npz_path=args.npz_path,
            csv_path=args.data_path,
            force_recompute=args.force_recompute_data,
            dataset=dataset_name,
        )
        if args.sensitivity is None and args.subsample_frac < 1.0:
            preloaded_data = subsample_train_split(preloaded_data, args.subsample_frac)

    # A. 若指定了 --tune-hgbdt，优先执行自动化超参数调优
    if args.tune_hgbdt:
        print("\n" + "=" * 90)
        print("🔧 启动 HistGBDT 自动化超参数调优流水线")
        print(f"• 目标数据集:   {dataset_name}")
        print(f"• 调优目标期别: {args.tune_task}")
        print(f"• 采样迭代次数: {args.tune_n_iter}")
        print(f"• 并行线程数:   {args.tune_n_jobs}")
        print(f"• 随机数种子:   {seed_list[0] if seed_list else 42}")
        print("=" * 90)

        tune_hist_gbdt(
            task=args.tune_task,
            n_iter=args.tune_n_iter,
            seed=seed_list[0] if seed_list else 42,
            n_jobs=args.tune_n_jobs,
            save_json=True,
            dataset=dataset_name,
            data=preloaded_data,
        )
        print("\n✅ HistGBDT 超参数调优完成！最优超参数已自动保存并挂载。")
        return

    # A2. 若指定了 --profile，执行模型参数量、训练速度与单请求 P99 延迟评测模块
    if args.profile:
        model_explicit = any(
            a in ("--model", "-m") or a.startswith("--model=") or a.startswith("-m=")
            for a in sys.argv[1:]
        )
        profile_targets = None if (not model_explicit or args.model == "all") else [args.model]
        run_efficiency_profile(
            model_names=profile_targets,
            dataset=dataset_name,
            data=preloaded_data,
            seed=seed_list[0] if seed_list else 42,
            batch_size=args.batch_size,
            weight_decay=args.weight_decay,
            w_orth=args.w_orth,
            w_reg=args.w_reg,
            dropout_rate=args.dropout_rate,
            lr_schedule=args.lr_schedule,
            lr_min_ratio=args.lr_min_ratio,
            lr_decay_epochs=args.lr_decay_epochs,
            profile_epochs=args.profile_epochs,
            profile_requests=args.profile_requests,
            out_dir=args.sensitivity_out_dir,
        )
        return

    # B. 若指定了 --sensitivity，执行超参数敏感性分析与顶刊绘图 (对应 plot_density.ipynb)
    if args.sensitivity is not None:
        if args.sensitivity == "both":
            modes = ["orth", "bins"]
        elif args.sensitivity == "all":
            modes = ["orth", "bins", "weight_decay", "batch_size"]
        elif args.sensitivity == "wd":
            modes = ["weight_decay"]
        elif args.sensitivity == "bs":
            modes = ["batch_size"]
        elif args.sensitivity == "cka":
            modes = ["orth_cka"]
        else:
            modes = [args.sensitivity]

        mode_param_map = {
            "orth": [float(x.strip()) for x in args.w_orth_list.split(",") if x.strip()],
            "orth_cka": [float(x.strip()) for x in args.w_orth_cka_list.split(",") if x.strip()],
            "bins": [int(x.strip()) for x in args.n_bins_list.split(",") if x.strip()],
            "weight_decay": [float(x.strip()) for x in args.weight_decay_list.split(",") if x.strip()],
            "batch_size": [int(x.strip()) for x in args.batch_size_list.split(",") if x.strip()],
        }

        for mode in modes:
            run_sensitivity_analysis(
                mode=mode,
                param_values=mode_param_map[mode],
                seeds=seed_list,
                epochs=args.epochs,
                batch_size=args.batch_size,
                weight_decay=args.weight_decay if args.weight_decay is not None else 0.1,
                w_orth=args.w_orth if args.w_orth is not None else 0.1,
                patience=args.patience,
                dropout_rate=args.dropout_rate,
                lr_schedule=args.lr_schedule,
                lr_min_ratio=args.lr_min_ratio,
                lr_decay_epochs=args.lr_decay_epochs,
                eval_split=args.sensitivity_split,
                out_dir=args.sensitivity_out_dir,
                plot_only=args.plot_only,
                force_rerun=args.force_rerun,
                show_plots=args.show_plots,
                dataset=dataset_name,
                data_path=args.data_path,
                npz_path=args.npz_path,
                force_recompute_data=args.force_recompute_data,
                subsample_frac=args.subsample_frac,
                compute_ece=args.ece,
            )
        return

    wd_str = f", weight_decay={args.weight_decay}" if args.weight_decay is not None else ""
    orth_str = f", w_orth={args.w_orth}" if args.w_orth is not None else ""
    ece_str = ", ece=True (10-bin EqFreq Adaptive ECE & Lowest-Decile ECE, 未加权)" if args.ece else ""
    sched_str = f", lr_schedule={args.lr_schedule}" + (f"(min={args.lr_min_ratio}, T={args.lr_decay_epochs or args.epochs})" if args.lr_schedule == "cosine" else "")
    print("\n" + "=" * 90)
    print("🌟 信贷风控双目标跨期预测系统启动")
    print(f"• JAX 版本: {jax.__version__} | 计算设备: {jax.devices()}")
    print(f"• 数据集:   {dataset_name}")
    print(f"• 目标模型: {args.model}")
    print(f"• 随机种子: {seed_list} (共 {len(seed_list)} 个种子)")
    print(f"• 超参设置: epochs={args.epochs}, batch_size={args.batch_size}, patience={args.patience}, dropout={args.dropout_rate}{sched_str}, w_reg={args.w_reg}{wd_str}{orth_str}{ece_str}")
    print("=" * 90)

    hard_extra_kw = {
        "dropout_rate": args.dropout_rate,
        "lr_schedule": args.lr_schedule,
        "lr_min_ratio": args.lr_min_ratio,
        "lr_decay_epochs": args.lr_decay_epochs,
    }
    if args.weight_decay is not None:
        hard_extra_kw["weight_decay"] = args.weight_decay
    if args.w_orth is not None:
        hard_extra_kw["w_orth"] = args.w_orth

    if args.model == "all":
        # 运行所有模型对照
        df_bench, per_seed_dfs = run_benchmark(
            seeds=seed_list,
            epochs=args.epochs,
            batch_size=args.batch_size,
            patience=args.patience,
            w_reg=args.w_reg,
            weight_decay=args.weight_decay,
            w_orth=args.w_orth,
            dropout_rate=args.dropout_rate,
            lr_schedule=args.lr_schedule,
            lr_min_ratio=args.lr_min_ratio,
            lr_decay_epochs=args.lr_decay_epochs,
            dataset=dataset_name,
            data=preloaded_data,
            return_per_seed=True,
            compute_ece=args.ece,
        )
        if "HardMonotonicRiskNet" in per_seed_dfs and "HistGBDT" in per_seed_dfs:
            print_and_save_wilcoxon_vs_gbdt(
                per_seed_dfs["HardMonotonicRiskNet"],
                per_seed_dfs["HistGBDT"],
                dataset=dataset_name,
                out_dir=args.sensitivity_out_dir,
            )
        # 若未跳过归因，额外运行 HardMonotonicRiskNet 的归因分析
        if not args.skip_attribution:
            print("\n正在获取 HardMonotonicRiskNet 最佳权重以进行 Case 归因...")
            _, _, best_model, data = run_10_seeds_hard_monotonic(
                seeds=[seed_list[0]],
                epochs=args.epochs,
                batch_size=args.batch_size,
                patience=args.patience,
                return_best_model=True,
                dataset=dataset_name,
                data=preloaded_data,
                **hard_extra_kw,
            )
            run_case_attribution(model_net=best_model, data=data, m=args.ig_steps, dataset=dataset_name)

    elif args.model in ["hard_monotonic", "HardMonotonicRiskNet"]:
        # 运行主模型
        df_res, stats, best_model, data = run_10_seeds_hard_monotonic(
            seeds=seed_list,
            epochs=args.epochs,
            batch_size=args.batch_size,
            patience=args.patience,
            return_best_model=True,
            dataset=dataset_name,
            data=preloaded_data,
            compute_ece=args.ece,
            **hard_extra_kw,
        )

        if args.wilcoxon:
            df_gbdt, _ = run_10_seeds_hist_gbdt(
                seeds=seed_list,
                return_best_model=False,
                dataset=dataset_name,
                data=data,
                compute_ece=args.ece,
            )
            print_and_save_wilcoxon_vs_gbdt(
                df_res,
                df_gbdt,
                dataset=dataset_name,
                out_dir=args.sensitivity_out_dir,
            )

        if not args.skip_attribution:
            run_case_attribution(model_net=best_model, data=data, m=args.ig_steps, dataset=dataset_name)

    else:
        # 运行指定基准模型
        df_res, stats = run_model_experiment(
            model_name=args.model,
            seeds=seed_list,
            epochs=args.epochs,
            batch_size=args.batch_size,
            patience=args.patience,
            w_reg=args.w_reg,
            weight_decay=args.weight_decay,
            w_orth=args.w_orth,
            dropout_rate=args.dropout_rate,
            lr_schedule=args.lr_schedule,
            lr_min_ratio=args.lr_min_ratio,
            lr_decay_epochs=args.lr_decay_epochs,
            return_best_model=False,
            dataset=dataset_name,
            data=preloaded_data,
            compute_ece=args.ece,
        )

        if args.wilcoxon:
            if args.model in ["hist_gbdt", "HistGBDT"]:
                df_gbdt = df_res
            else:
                df_gbdt, _ = run_10_seeds_hist_gbdt(
                    seeds=seed_list,
                    return_best_model=False,
                    dataset=dataset_name,
                    data=preloaded_data,
                    compute_ece=args.ece,
                )
            df_hard, _ = run_10_seeds_hard_monotonic(
                seeds=seed_list,
                epochs=args.epochs,
                batch_size=args.batch_size,
                patience=args.patience,
                return_best_model=False,
                dataset=dataset_name,
                data=preloaded_data,
                compute_ece=args.ece,
                **hard_extra_kw,
            )
            print_and_save_wilcoxon_vs_gbdt(
                df_hard,
                df_gbdt,
                dataset=dataset_name,
                out_dir=args.sensitivity_out_dir,
            )


if __name__ == "__main__":
    main()
