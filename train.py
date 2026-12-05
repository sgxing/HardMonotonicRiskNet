import os
# ---- ★ 可复现性 (Mac M5 / Apple Silicon + Metal 后端) ----
os.environ['JAX_PLATFORM_NAME'] = 'mps'
os.environ['JAX_MPS_ASYNC_DISPATCH'] = '0'
import functools
import json
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import jax
import jax.numpy as jnp
from flax import nnx
import optax
import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn.metrics import log_loss
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import RandomizedSearchCV, PredefinedSplit

import model
import common
from read_and_feature import load_data, normalize_dataset_name


def _resolve_data(
    dataset: str = "lending_club",
    data: Optional[Dict[str, np.ndarray]] = None,
    npz_path: Optional[str] = None,
    csv_path: Optional[str] = None,
    force_recompute: bool = False,
) -> Dict[str, Any]:
    if data is not None:
        return data
    return load_data(npz_path=npz_path, csv_path=csv_path, force_recompute=force_recompute, dataset=dataset)


def _shuffle_epoch_arrays(perm: np.ndarray, *arrays: jax.Array) -> Tuple[jax.Array, ...]:
    """Epoch 级一次性设备端重排，将内层逐 batch 随机离散 gather 转为零开销连续切片。"""
    perm_j = jnp.asarray(perm, dtype=jnp.int32)
    return tuple(arr[perm_j] for arr in arrays)


@functools.lru_cache(maxsize=64)
def _cached_adamw(
    lr: float,
    weight_decay: float,
    lr_schedule: str,
    decay_steps: int,
    lr_min_ratio: float,
):
    if lr_schedule == "cosine" and decay_steps > 0:
        lr_or_fn = optax.cosine_decay_schedule(
            init_value=lr,
            decay_steps=decay_steps,
            alpha=lr_min_ratio,
        )
    elif lr_schedule == "constant":
        lr_or_fn = lr
    else:
        raise ValueError(f"未知 lr_schedule: {lr_schedule}，可选 'cosine' 或 'constant'")
    return optax.adamw(lr_or_fn, weight_decay=weight_decay)


def _get_adamw_tx(
    lr: float,
    weight_decay: float,
    lr_schedule: str = "constant",
    decay_steps: int = 0,
    lr_min_ratio: float = 0.05,
):
    """复用同一超参配置的 Optax 优化器变换，避免跨种子 GraphDef 失效触发重复 JIT 编译。"""
    norm_steps = max(0, int(decay_steps)) if lr_schedule == "cosine" else 0
    return _cached_adamw(
        float(lr),
        float(weight_decay),
        str(lr_schedule),
        norm_steps,
        float(lr_min_ratio),
    )


def _build_adamw_optimizer(
    net: nnx.Module,
    n_samples: int,
    batch_size: int,
    epochs: int,
    lr: float,
    weight_decay: float,
    lr_schedule: str = "constant",
    lr_min_ratio: float = 0.05,
    lr_decay_epochs: Optional[int] = None,
) -> nnx.Optimizer:
    """构建缓存复用的 AdamW 优化器，支持 Cosine 余弦退火与恒定学习率。"""
    n_batches = max(1, int(np.ceil(n_samples / batch_size)))
    decay_epochs = max(1, int(lr_decay_epochs if lr_decay_epochs is not None else epochs))
    tx = _get_adamw_tx(
        lr=lr,
        weight_decay=weight_decay,
        lr_schedule=lr_schedule,
        decay_steps=decay_epochs * n_batches,
        lr_min_ratio=lr_min_ratio,
    )
    return nnx.Optimizer(net, tx, wrt=nnx.Param)


def _hgbdt_params_path(dataset: str = "lending_club") -> str:
    ds = normalize_dataset_name(dataset)
    fname = "hgbdt_best_params.json" if ds == "lending_club" else f"hgbdt_best_params_{ds}.json"
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), fname)


# ====================================================================
# 通用评估与汇总格式化函数
# ====================================================================

def compute_standard_eval_metrics(
    p2: np.ndarray,
    p6: np.ndarray,
    y2: np.ndarray,
    y6: np.ndarray,
    compute_rectified: bool = False,
    eps_vr: float = 0.0,
    compute_ece: bool = False,
    ece_bins: int = 10,
) -> Dict[str, float]:
    """
    统一计算风控双目标的核心评估指标:
    - 短期 (MOB3): AUC, KS, LogLoss
    - 长期 (MOB6): AUC, KS, LogLoss
    - 跨期单调违规率 VR: P(MOB6) < P(MOB3) - eps
    - 可选后验规则修正: P(MOB6_rect) = max(P(MOB3), P(MOB6))
    - 可选校准度评估 (compute_ece=True): 10-bin equal-frequency Adaptive ECE 与 lowest-risk decile ECE (未加权)
    """
    y2_a = np.asarray(y2, dtype=np.float32)
    y6_a = np.asarray(y6, dtype=np.float32)
    p2_a = np.asarray(p2, dtype=np.float32)
    p6_a = np.asarray(p6, dtype=np.float32)

    auc2, ks2 = common.compute_metrics_cpu(p2_a, y2_a)
    auc6, ks6 = common.compute_metrics_cpu(p6_a, y6_a)

    p2_clip = np.clip(p2_a, 1e-15, 1.0 - 1e-15)
    p6_clip = np.clip(p6_a, 1e-15, 1.0 - 1e-15)
    loss2 = float(log_loss(y2_a, p2_clip))
    loss6 = float(log_loss(y6_a, p6_clip))

    # 跨期倒挂违规统计
    is_violation = (p6_a < p2_a - eps_vr)
    n_violations = int(np.sum(is_violation))
    vr_pct = float(np.mean(is_violation)) * 100.0

    metrics: Dict[str, float] = {
        "auc_mob3": float(auc2),
        "ks_mob3": float(ks2),
        "loss_mob3": float(loss2),
        "auc_mob6": float(auc6),
        "ks_mob6": float(ks6),
        "loss_mob6": float(loss6),
        "violation_rate": float(vr_pct / 100.0),
        "vr_pct": float(vr_pct),
        "violations_count": float(n_violations),
        "total_samples": float(len(p6_a)),
    }

    if compute_ece:
        aece3, ld_ece3 = common.compute_adaptive_ece_cpu(p2_a, y2_a, n_bins=ece_bins)
        aece6, ld_ece6 = common.compute_adaptive_ece_cpu(p6_a, y6_a, n_bins=ece_bins)
        metrics.update({
            "adaptive_ece_mob3": float(aece3),
            "lowest_decile_ece_mob3": float(ld_ece3),
            "adaptive_ece_mob6": float(aece6),
            "lowest_decile_ece_mob6": float(ld_ece6),
        })

    if compute_rectified:
        p6_rect = np.maximum(p2_a, p6_a)
        auc6_rect, ks6_rect = common.compute_metrics_cpu(p6_rect, y6_a)
        p6_rect_clip = np.clip(p6_rect, 1e-15, 1.0 - 1e-15)
        loss6_rect = float(log_loss(y6_a, p6_rect_clip))
        metrics.update({
            "auc_mob6_rect": float(auc6_rect),
            "ks_mob6_rect": float(ks6_rect),
            "loss_mob6_rect": float(loss6_rect),
            "vr_pct_rect": 0.0,
        })
        if compute_ece:
            aece6_rect, ld_ece6_rect = common.compute_adaptive_ece_cpu(p6_rect, y6_a, n_bins=ece_bins)
            metrics.update({
                "adaptive_ece_mob6_rect": float(aece6_rect),
                "lowest_decile_ece_mob6_rect": float(ld_ece6_rect),
            })

    return metrics


def _print_ece_metrics_if_present(metrics: Dict[str, float], indent: str = "    "):
    if "adaptive_ece_mob3" not in metrics:
        return
    print(
        f"{indent}ECE (10-bin EqFreq, 未加权) | "
        f"MOB3: Adaptive={metrics['adaptive_ece_mob3']:.5f}, LowDecile={metrics['lowest_decile_ece_mob3']:.5f} | "
        f"MOB6: Adaptive={metrics['adaptive_ece_mob6']:.5f}, LowDecile={metrics['lowest_decile_ece_mob6']:.5f}"
    )
    if "adaptive_ece_mob6_rect" in metrics:
        print(
            f"{indent}ECE Post-hoc Rect MOB6: Adaptive={metrics['adaptive_ece_mob6_rect']:.5f}, "
            f"LowDecile={metrics['lowest_decile_ece_mob6_rect']:.5f}"
        )


def to_device_arrays(data: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """
    预先将训练集、验证集和测试集特征及标签转化为 JAX Device Array 驻留显存，
    消除各批次循环切片时 Host-to-Device 流式通信的内存分配延迟与调度抖动。
    """
    return {
        "X_train": jnp.asarray(data["X_train"], dtype=jnp.float32),
        "y_train_mob3": jnp.asarray(data["y_train_mob3"], dtype=jnp.float32),
        "y_train_mob6": jnp.asarray(data["y_train_mob6"], dtype=jnp.float32),
        "X_valid": jnp.asarray(data["X_valid"], dtype=jnp.float32),
        "y_valid_mob3": jnp.asarray(data["y_valid_mob3"], dtype=jnp.float32),
        "y_valid_mob6": jnp.asarray(data["y_valid_mob6"], dtype=jnp.float32),
        "X_test": jnp.asarray(data["X_test"], dtype=jnp.float32),
        "y_test_mob3": data["y_test_mob3"],
        "y_test_mob6": data["y_test_mob6"],
    }


def compute_stats_summary(df_results: pd.DataFrame, has_rectified: bool = False) -> Dict[str, Dict[str, float]]:
    cols = [
        "auc_mob3", "ks_mob3", "loss_mob3",
        "auc_mob6", "ks_mob6", "loss_mob6",
        "vr_pct",
        "adaptive_ece_mob3", "lowest_decile_ece_mob3",
        "adaptive_ece_mob6", "lowest_decile_ece_mob6",
    ]
    if has_rectified and "auc_mob6_rect" in df_results.columns:
        cols += [
            "auc_mob6_rect", "ks_mob6_rect", "loss_mob6_rect", "vr_pct_rect",
            "adaptive_ece_mob6_rect", "lowest_decile_ece_mob6_rect",
        ]

    stats: Dict[str, Dict[str, float]] = {}
    for col in cols:
        if col in df_results.columns:
            m = float(df_results[col].mean())
            s = float(df_results[col].std(ddof=1)) if len(df_results) > 1 else 0.0
            stats[col] = {"mean": m, "std": s}
    return stats


def print_experiment_summary(
    model_name: str,
    df_results: pd.DataFrame,
    stats_summary: Dict[str, Dict[str, float]],
    has_rectified: bool = False
):
    print("\n" + "=" * 96)
    print(f"📊 {model_name} 10 独立随机种子测试集评测总榜 (Test Set)")
    print("=" * 96)
    cols_show = [
        "seed", "best_epoch",
        "auc_mob3", "ks_mob3", "loss_mob3",
        "auc_mob6", "ks_mob6", "loss_mob6",
        "vr_pct",
        "adaptive_ece_mob3", "lowest_decile_ece_mob3",
        "adaptive_ece_mob6", "lowest_decile_ece_mob6",
    ]
    cols_exist = [c for c in cols_show if c in df_results.columns]
    print(df_results[cols_exist].to_string(index=False))

    print("\n" + "-" * 96)
    print(f"🏆 【顶刊论文标准汇报格式 (Mean ± Std, {len(df_results)} Seeds)】: {model_name}")
    print("-" * 96)
    m2 = stats_summary["auc_mob3"]["mean"]
    s2 = stats_summary["auc_mob3"]["std"]
    k2 = stats_summary["ks_mob3"]["mean"]
    sk2 = stats_summary["ks_mob3"]["std"]
    l2 = stats_summary["loss_mob3"]["mean"]
    sl2 = stats_summary["loss_mob3"]["std"]

    m6 = stats_summary["auc_mob6"]["mean"]
    s6 = stats_summary["auc_mob6"]["std"]
    k6 = stats_summary["ks_mob6"]["mean"]
    sk6 = stats_summary["ks_mob6"]["std"]
    l6 = stats_summary["loss_mob6"]["mean"]
    sl6 = stats_summary["loss_mob6"]["std"]

    mvr = stats_summary["vr_pct"]["mean"]
    svr = stats_summary["vr_pct"]["std"]

    print(f"  • MOB3 (短期3月): AUC = {m2:.4f} ± {s2:.4f} | KS = {k2:.4f} ± {sk2:.4f} | LogLoss = {l2:.5f} ± {sl2:.5f}")
    print(f"  • MOB6 (长期6月): AUC = {m6:.4f} ± {s6:.4f} | KS = {k6:.4f} ± {sk6:.4f} | LogLoss = {l6:.5f} ± {sl6:.5f}")
    print(f"  • 跨期倒挂违规率 VR: {mvr:.2f}% ± {svr:.2f}%")
    if "adaptive_ece_mob3" in stats_summary:
        print(
            f"  • MOB3 ECE (10-bin EqFreq, 未加权): "
            f"Adaptive ECE = {stats_summary['adaptive_ece_mob3']['mean']:.5f} ± {stats_summary['adaptive_ece_mob3']['std']:.5f} | "
            f"Lowest-Decile ECE = {stats_summary['lowest_decile_ece_mob3']['mean']:.5f} ± {stats_summary['lowest_decile_ece_mob3']['std']:.5f}"
        )
        print(
            f"  • MOB6 ECE (10-bin EqFreq, 未加权): "
            f"Adaptive ECE = {stats_summary['adaptive_ece_mob6']['mean']:.5f} ± {stats_summary['adaptive_ece_mob6']['std']:.5f} | "
            f"Lowest-Decile ECE = {stats_summary['lowest_decile_ece_mob6']['mean']:.5f} ± {stats_summary['lowest_decile_ece_mob6']['std']:.5f}"
        )

    if has_rectified and "auc_mob6_rect" in stats_summary:
        m6r = stats_summary["auc_mob6_rect"]["mean"]
        s6r = stats_summary["auc_mob6_rect"]["std"]
        k6r = stats_summary["ks_mob6_rect"]["mean"]
        sk6r = stats_summary["ks_mob6_rect"]["std"]
        l6r = stats_summary["loss_mob6_rect"]["mean"]
        sl6r = stats_summary["loss_mob6_rect"]["std"]
        print(f"  • MOB6 (Post-hoc Max 修正后): AUC = {m6r:.4f} ± {s6r:.4f} | KS = {k6r:.4f} ± {sk6r:.4f} | LogLoss = {l6r:.5f} ± {sl6r:.5f} | VR = 0.00%")
        if "adaptive_ece_mob6_rect" in stats_summary:
            print(
                f"  • MOB6 ECE (Post-hoc Max 修正后): "
                f"Adaptive ECE = {stats_summary['adaptive_ece_mob6_rect']['mean']:.5f} ± {stats_summary['adaptive_ece_mob6_rect']['std']:.5f} | "
                f"Lowest-Decile ECE = {stats_summary['lowest_decile_ece_mob6_rect']['mean']:.5f} ± {stats_summary['lowest_decile_ece_mob6_rect']['std']:.5f}"
            )
    print("=" * 96)


# ====================================================================
# 1. HardMonotonicRiskNet (硬单调因果解耦网络，本研究核心提出模型)
# ====================================================================

@nnx.jit
def train_step_hard(
    net: model.HardMonotonicRiskNet,
    optimizer: nnx.Optimizer,
    x: jax.Array,
    y_st: jax.Array,
    y_lt: jax.Array,
    weights: Dict[str, float]
) -> Tuple[jax.Array, Dict[str, jax.Array]]:
    def loss_fn(m):
        outputs = m(x, training=True)
        loss, metrics = common.compute_loss_hard(outputs, y_st, y_lt, weights)
        return loss, metrics

    (loss, metrics), grads = nnx.value_and_grad(loss_fn, has_aux=True)(net)
    optimizer.update(net, grads)
    return loss, metrics


@nnx.jit
def predict_batch_hard(net: model.HardMonotonicRiskNet, x: jax.Array):
    outputs = net(x, training=False)
    loss_orth = common.compute_orth_loss(outputs["z_s"], outputs["z_st"], outputs["z_lt"])
    return outputs["pred_st"], outputs["pred_lt"], outputs["logit_st"], outputs["logit_lt"], loss_orth


def evaluate_hard(
    net: model.HardMonotonicRiskNet,
    X: np.ndarray,
    y_st: np.ndarray,
    y_lt: np.ndarray,
    batch_size: int = 8192,
    compute_ece: bool = False,
) -> Dict[str, float]:
    preds_st_list, preds_lt_list = [], []
    logits_st_list, logits_lt_list = [], []
    loss_orth_sum = 0.0
    for i in range(0, len(X), batch_size):
        xb = jnp.asarray(X[i:i + batch_size])
        pst, plt, lst, llt, b_orth = predict_batch_hard(net, xb)
        preds_st_list.append(np.asarray(pst))
        preds_lt_list.append(np.asarray(plt))
        logits_st_list.append(np.asarray(lst))
        logits_lt_list.append(np.asarray(llt))
        loss_orth_sum += float(b_orth) * len(xb)

    pst = np.concatenate(preds_st_list, axis=0)
    plt = np.concatenate(preds_lt_list, axis=0)
    lst = np.concatenate(logits_st_list, axis=0)
    llt = np.concatenate(logits_lt_list, axis=0)

    loss_task_st = float(jnp.mean(optax.sigmoid_binary_cross_entropy(jnp.array(lst), jnp.array(y_st, dtype=jnp.float32))))
    loss_task_lt = float(jnp.mean(optax.sigmoid_binary_cross_entropy(jnp.array(llt), jnp.array(y_lt, dtype=jnp.float32))))
    loss_task = loss_task_st + loss_task_lt

    metrics = compute_standard_eval_metrics(pst, plt, y_st, y_lt, compute_rectified=False, compute_ece=compute_ece)
    metrics["loss_task"] = loss_task
    metrics["loss_task_st"] = loss_task_st
    metrics["loss_task_lt"] = loss_task_lt
    metrics["loss_orth"] = loss_orth_sum / max(len(X), 1)
    return metrics


def train_single_seed_hard_monotonic(
    seed: int,
    data: Dict[str, np.ndarray],
    bin_edges: np.ndarray,
    epochs: int = 100,
    batch_size: int = 512,
    lr: float = 5e-4,
    weight_decay: float = 0.5,
    w_orth: float = 2.0,
    patience: int = 20,
    dropout_rate: float = 0.5,
    lr_schedule: str = "cosine",
    lr_min_ratio: float = 0.05,
    lr_decay_epochs: Optional[int] = None,
    verbose: bool = True,
    eval_test: bool = True,
    compute_ece: bool = False,
) -> Tuple[Dict[str, float], model.HardMonotonicRiskNet]:
    np.random.seed(seed)
    rngs = nnx.Rngs(seed)

    X_tr_arr = jnp.asarray(data["X_train"], dtype=jnp.float32)
    y_tr_st_arr = jnp.asarray(data["y_train_mob3"], dtype=jnp.float32)
    y_tr_lt_arr = jnp.asarray(data["y_train_mob6"], dtype=jnp.float32)
    X_va_arr = jnp.asarray(data["X_valid"], dtype=jnp.float32)
    y_valid_st = data["y_valid_mob3"]
    y_valid_lt = data["y_valid_mob6"]
    X_te_arr = jnp.asarray(data["X_test"], dtype=jnp.float32)
    y_test_st = data["y_test_mob3"]
    y_test_lt = data["y_test_mob6"]

    net = model.HardMonotonicRiskNet(
        rngs=rngs,
        num_static_features=X_tr_arr.shape[1],
        bin_edges=bin_edges,
        static_hidden=128,
        dropout_rate=dropout_rate
    )
    n_samples = len(X_tr_arr)
    n_batches = int(np.ceil(n_samples / batch_size))
    optimizer = _build_adamw_optimizer(
        net, n_samples, batch_size, epochs, lr, weight_decay,
        lr_schedule=lr_schedule, lr_min_ratio=lr_min_ratio, lr_decay_epochs=lr_decay_epochs,
    )
    weights = {"w_orth": w_orth}

    best_val_score = 9999.0
    best_state = None
    best_epoch = 0
    best_train_orth = 0.0
    best_val_orth = 0.0
    wait = 0

    t_start = time.time()
    for epoch in range(1, epochs + 1):
        perm = np.random.permutation(n_samples)
        Xs, y2s, y6s = _shuffle_epoch_arrays(perm, X_tr_arr, y_tr_st_arr, y_tr_lt_arr)
        loss_acc = jnp.float32(0.0) if verbose else None
        orth_acc = jnp.float32(0.0)
        for b in range(n_batches):
            s = b * batch_size
            e = min(s + batch_size, n_samples)
            loss, batch_metrics = train_step_hard(net, optimizer, Xs[s:e], y2s[s:e], y6s[s:e], weights)
            if verbose:
                loss_acc = loss_acc + loss
            orth_acc = orth_acc + batch_metrics["loss_orth"]

        val_metrics = evaluate_hard(net, X_va_arr, y_valid_st, y_valid_lt)
        val_score = val_metrics["loss_task"]
        is_best = val_score < best_val_score
        train_loss_avg = float(loss_acc) / n_batches if verbose else 0.0
        train_orth_avg = float(orth_acc) / n_batches if (verbose or is_best) else 0.0
        if is_best:
            best_val_score = val_score
            best_state = jax.tree.map(jnp.array, nnx.state(net))
            best_epoch = epoch
            best_train_orth = train_orth_avg
            best_val_orth = val_metrics["loss_orth"]
            wait = 0
        else:
            wait += 1

        if verbose:
            mark = " ★" if is_best else ""
            print(
                f"    Epoch {epoch:03d}/{epochs:03d} | "
                f"Train Loss={train_loss_avg:.5f}, loss_orth={train_orth_avg:.6f} | "
                f"Val Loss={val_score:.5f}, loss_orth={val_metrics['loss_orth']:.6f} | "
                f"Val AUC(M3/M6)={val_metrics['auc_mob3']:.4f}/{val_metrics['auc_mob6']:.4f}{mark}"
            )

        if not is_best and wait >= patience:
            break

    if best_state is not None:
        nnx.update(net, best_state)

    train_time = time.time() - t_start
    test_metrics = evaluate_hard(net, X_te_arr, y_test_st, y_test_lt, compute_ece=compute_ece) if eval_test else {}
    test_metrics["seed"] = seed
    test_metrics["best_epoch"] = best_epoch
    test_metrics["train_time_sec"] = train_time
    test_metrics["train_loss_orth"] = best_train_orth
    test_metrics["val_loss_orth"] = best_val_orth

    if verbose and eval_test:
        print(f"  ✓ [Seed {seed:4d}] 完成 (耗时 {train_time:.1f}s, Best Epoch {best_epoch}): "
              f"MOB6 AUC={test_metrics['auc_mob6']:.4f}, KS={test_metrics['ks_mob6']:.4f} | "
              f"MOB3 AUC={test_metrics['auc_mob3']:.4f}, KS={test_metrics['ks_mob3']:.4f} | "
              f"loss_orth={test_metrics['loss_orth']:.6f} | VR={test_metrics['vr_pct']:.2f}%")
        _print_ece_metrics_if_present(test_metrics)

    return test_metrics, net


def run_10_seeds_hard_monotonic(
    seeds: Optional[List[int]] = None,
    epochs: int = 100,
    batch_size: int = 512,
    lr: float = 5e-4,
    weight_decay: float = 0.5,
    w_orth: float = 2,
    patience: int = 20,
    dropout_rate: float = 0.5,
    lr_schedule: str = "cosine",
    lr_min_ratio: float = 0.05,
    lr_decay_epochs: Optional[int] = None,
    return_best_model: bool = False,
    dataset: str = "lending_club",
    data: Optional[Dict[str, np.ndarray]] = None,
    compute_ece: bool = False,
) -> Union[Tuple[pd.DataFrame, Dict[str, Dict[str, float]]], Tuple[pd.DataFrame, Dict[str, Dict[str, float]], model.HardMonotonicRiskNet, Dict[str, np.ndarray]]]:
    if seeds is None:
        seeds = [42, 100, 2024, 777, 999, 200, 300, 400, 500, 600]

    ds = normalize_dataset_name(dataset)
    print("=" * 90)
    print(f"🚀 开始 HardMonotonicRiskNet (硬单调因果解耦网络) 训练评估 [{ds}] (Seeds: {seeds})")
    print("=" * 90)

    data = _resolve_data(dataset=ds, data=data)
    bin_edges = common.compute_bin_edges(data["X_train"], n_bins=20)
    dev_data = to_device_arrays(data)

    results = []
    best_model = None
    seed_42_model = None
    best_loss = 9999.0
    t_start = time.time()

    for idx, seed in enumerate(seeds, 1):
        print(f"\n[{idx}/{len(seeds)}] 正在运行 Seed = {seed} ...")
        res, trained_net = train_single_seed_hard_monotonic(
            seed=seed,
            data=dev_data,
            bin_edges=bin_edges,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            w_orth=w_orth,
            patience=patience,
            dropout_rate=dropout_rate,
            lr_schedule=lr_schedule,
            lr_min_ratio=lr_min_ratio,
            lr_decay_epochs=lr_decay_epochs,
            verbose=True,
            compute_ece=compute_ece,
        )
        results.append(res)
        if seed == 42:
            seed_42_model = trained_net
        if best_model is None or res.get("loss_task", 9999.0) < best_loss:
            best_loss = res.get("loss_task", 9999.0)
            best_model = trained_net

    df_results = pd.DataFrame(results)
    stats_summary = compute_stats_summary(df_results, has_rectified=False)
    print_experiment_summary("HardMonotonicRiskNet", df_results, stats_summary, has_rectified=False)

    selected_model = seed_42_model if seed_42_model is not None else best_model
    if return_best_model:
        return df_results, stats_summary, selected_model, data
    return df_results, stats_summary


# 向后兼容接口
run_10_seeds_experiment = run_10_seeds_hard_monotonic
train_single_seed = train_single_seed_hard_monotonic
evaluate = evaluate_hard


# ====================================================================
# 2. BaseMTL (标准共享底层多任务网络, Caruana 1997)
# ====================================================================

@nnx.jit
def train_step_base_mtl(model_net: model.BaseMTL, optimizer: nnx.Optimizer, batch_x: jax.Array, y2: jax.Array, y6: jax.Array, w_reg: float = 0.0):
    def loss_fn(m):
        logits_mob3, logits_mob6 = m(batch_x, training=True)
        loss6 = jnp.mean(optax.sigmoid_binary_cross_entropy(logits_mob6.squeeze(-1), y6))
        loss2 = jnp.mean(optax.sigmoid_binary_cross_entropy(logits_mob3.squeeze(-1), y2))
        pred_st = jax.nn.sigmoid(logits_mob3)
        pred_lt = jax.nn.sigmoid(logits_mob6)
        reg_loss = jnp.mean(jnp.maximum(0.0, pred_st - pred_lt))
        return loss6 + loss2 + w_reg * reg_loss

    loss, grads = nnx.value_and_grad(loss_fn)(model_net)
    optimizer.update(model_net, grads)
    return loss


@nnx.jit
def eval_forward_base_mtl(model_net: model.BaseMTL, batch_x: jax.Array):
    logits_mob3, logits_mob6 = model_net(batch_x, training=False)
    p_mob3 = jax.nn.sigmoid(logits_mob3).squeeze(-1)
    p_mob6 = jax.nn.sigmoid(logits_mob6).squeeze(-1)
    return p_mob3, p_mob6


def evaluate_base_mtl(
    model_net: model.BaseMTL,
    X: np.ndarray,
    y2: np.ndarray,
    y6: np.ndarray,
    eval_bs: int = 1024,
    compute_ece: bool = False,
) -> Tuple[float, Dict[str, float]]:
    N = len(y6)
    p2_list, p6_list = [], []
    for s in range(0, N, eval_bs):
        e = min(s + eval_bs, N)
        p2_b, p6_b = eval_forward_base_mtl(model_net, X[s:e])
        p2_list.append(np.asarray(p2_b))
        p6_list.append(np.asarray(p6_b))

    p2 = np.concatenate(p2_list)
    p6 = np.concatenate(p6_list)
    metrics = compute_standard_eval_metrics(p2, p6, y2, y6, compute_rectified=False, compute_ece=compute_ece)
    total_loss = metrics["loss_mob3"] + metrics["loss_mob6"]
    return total_loss, metrics


def train_single_seed_base_mtl(
    seed: int,
    data: Dict[str, np.ndarray],
    epochs: int = 100,
    batch_size: int = 512,
    lr: float = 5e-4,
    weight_decay: float = 0.1,
    patience: int = 20,
    w_reg: float = 5.0,
    dropout_rate: float = 0.5,
    lr_schedule: str = "constant",
    lr_min_ratio: float = 0.05,
    lr_decay_epochs: Optional[int] = None,
    verbose: bool = True,
    compute_ece: bool = False,
) -> Tuple[Dict[str, float], model.BaseMTL]:
    np.random.seed(seed)
    rngs = nnx.Rngs(seed)

    X_tr_arr = jnp.asarray(data["X_train"], dtype=jnp.float32)
    y_train_3 = jnp.asarray(data["y_train_mob3"], dtype=jnp.float32)
    y_train_6 = jnp.asarray(data["y_train_mob6"], dtype=jnp.float32)
    X_va_arr = jnp.asarray(data["X_valid"], dtype=jnp.float32)
    y_valid_3 = jnp.asarray(data["y_valid_mob3"], dtype=jnp.float32)
    y_valid_6 = jnp.asarray(data["y_valid_mob6"], dtype=jnp.float32)
    X_te_arr = jnp.asarray(data["X_test"], dtype=jnp.float32)
    y_test_3 = data["y_test_mob3"]
    y_test_6 = data["y_test_mob6"]

    net = model.BaseMTL(
        rngs=rngs,
        num_static_features=X_tr_arr.shape[1],
        shared_hidden=128,
        head_hidden=64,
        dropout_rate=dropout_rate
    )
    N_train = len(y_train_6)
    optimizer = _build_adamw_optimizer(
        net, N_train, batch_size, epochs, lr, weight_decay,
        lr_schedule=lr_schedule, lr_min_ratio=lr_min_ratio, lr_decay_epochs=lr_decay_epochs,
    )
    best_val_loss = 9999.0
    best_state = None
    best_epoch = 0
    wait = 0
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        perm = np.random.permutation(N_train)
        Xs, y2s, y6s = _shuffle_epoch_arrays(perm, X_tr_arr, y_train_3, y_train_6)
        for s in range(0, N_train, batch_size):
            e = min(s + batch_size, N_train)
            train_step_base_mtl(net, optimizer, Xs[s:e], y2s[s:e], y6s[s:e], w_reg=w_reg)

        val_loss, _ = evaluate_base_mtl(net, X_va_arr, y_valid_3, y_valid_6)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = jax.tree.map(jnp.array, nnx.state(net))
            best_epoch = epoch
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    if best_state is not None:
        nnx.update(net, best_state)

    train_time = time.time() - t_start
    _, test_metrics = evaluate_base_mtl(net, X_te_arr, y_test_3, y_test_6, compute_ece=compute_ece)
    test_metrics["seed"] = seed
    test_metrics["best_epoch"] = best_epoch
    test_metrics["train_time_sec"] = train_time

    if verbose:
        print(f"  ✓ [Seed {seed:4d}] 完成 (耗时 {train_time:.1f}s, Best Epoch {best_epoch}): "
              f"MOB6 AUC={test_metrics['auc_mob6']:.4f}, KS={test_metrics['ks_mob6']:.4f} | "
              f"MOB3 AUC={test_metrics['auc_mob3']:.4f}, KS={test_metrics['ks_mob3']:.4f} | "
              f"VR={test_metrics['vr_pct']:.2f}%")
        _print_ece_metrics_if_present(test_metrics)

    return test_metrics, net


def run_10_seeds_base_mtl(
    seeds: Optional[List[int]] = None,
    epochs: int = 100,
    batch_size: int = 512,
    lr: float = 5e-4,
    weight_decay: float = 0.1,
    patience: int = 20,
    w_reg: float = 5.0,
    dropout_rate: float = 0.5,
    lr_schedule: str = "constant",
    lr_min_ratio: float = 0.05,
    lr_decay_epochs: Optional[int] = None,
    return_best_model: bool = False,
    dataset: str = "lending_club",
    data: Optional[Dict[str, np.ndarray]] = None,
    compute_ece: bool = False,
) -> Union[Tuple[pd.DataFrame, Dict[str, Dict[str, float]]], Tuple[pd.DataFrame, Dict[str, Dict[str, float]], model.BaseMTL, Dict[str, np.ndarray]]]:
    if seeds is None:
        seeds = [42, 100, 2024, 777, 999, 200, 300, 400, 500, 600]

    ds = normalize_dataset_name(dataset)
    print("=" * 90)
    print(f"🚀 开始 BaseMTL (Caruana 1997 / Shared-Bottom) 训练评估 [{ds}] (Seeds: {seeds})")
    print("=" * 90)

    data = _resolve_data(dataset=ds, data=data)
    dev_data = to_device_arrays(data)
    results = []
    best_model = None
    best_loss = 9999.0

    for idx, seed in enumerate(seeds, 1):
        print(f"\n[{idx}/{len(seeds)}] 正在运行 Seed = {seed} ...")
        res, trained_net = train_single_seed_base_mtl(
            seed=seed, data=dev_data, epochs=epochs, batch_size=batch_size, lr=lr,
            weight_decay=weight_decay, patience=patience, w_reg=w_reg, dropout_rate=dropout_rate,
            lr_schedule=lr_schedule, lr_min_ratio=lr_min_ratio, lr_decay_epochs=lr_decay_epochs,
            verbose=True, compute_ece=compute_ece,
        )
        results.append(res)
        cur_loss = res["loss_mob3"] + res["loss_mob6"]
        if best_model is None or cur_loss < best_loss:
            best_loss = cur_loss
            best_model = trained_net

    df_results = pd.DataFrame(results)
    stats_summary = compute_stats_summary(df_results, has_rectified=False)
    print_experiment_summary("BaseMTL", df_results, stats_summary, has_rectified=False)

    if return_best_model:
        return df_results, stats_summary, best_model, data
    return df_results, stats_summary


# ====================================================================
# 3. HybridCreditModel_STL (独立双单任务 MLP + Post-hoc 修正)
# ====================================================================

@nnx.jit
def train_step_stl_weighted(model_net: model.HybridCreditModel_STL, optimizer: nnx.Optimizer, x: jax.Array, y: jax.Array, pos_weight: float = 1.0):
    def loss_fn(m):
        logits = m(x, training=True).squeeze(-1)
        bce = optax.sigmoid_binary_cross_entropy(logits, y)
        weights = jnp.where(y == 1.0, pos_weight, 1.0)
        return jnp.mean(weights * bce)

    loss, grads = nnx.value_and_grad(loss_fn)(model_net)
    optimizer.update(model_net, grads)
    return loss


def predict_proba_stl(model_net: model.HybridCreditModel_STL, X: Union[np.ndarray, jax.Array], batch_size: int = 2048) -> np.ndarray:
    N = len(X)
    preds = []
    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        logits = model_net(X[s:e], training=False)
        p = jax.nn.sigmoid(logits).squeeze(-1)
        preds.append(np.asarray(p))
    return np.concatenate(preds)


def eval_loss_stl(model_net: model.HybridCreditModel_STL, X: Union[np.ndarray, jax.Array], y: np.ndarray, batch_size: int = 1024) -> float:
    p = predict_proba_stl(model_net, X, batch_size=batch_size)
    p_clip = np.clip(p, 1e-15, 1.0 - 1e-15)
    return float(log_loss(y, p_clip))


def train_single_mlp_stl(
    task_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_valid: np.ndarray,
    y_valid: np.ndarray,
    seed: int,
    epochs: int = 100,
    batch_size: int = 512,
    lr: float = 5e-4,
    weight_decay: float = 0.1,
    patience: int = 20,
    pos_weight: float = 1.0,
    dropout_rate: float = 0.5,
    lr_schedule: str = "constant",
    lr_min_ratio: float = 0.05,
    lr_decay_epochs: Optional[int] = None,
) -> Tuple[model.HybridCreditModel_STL, int]:
    np.random.seed(seed)
    rngs = nnx.Rngs(seed)
    net = model.HybridCreditModel_STL(
        rngs=rngs,
        num_static_features=X_train.shape[1],
        embed_hidden=128,
        dropout_rate=dropout_rate
    )
    X_tr_arr = jnp.asarray(X_train, dtype=jnp.float32)
    y_train_jax = jnp.asarray(y_train, dtype=jnp.float32)
    X_va_arr = jnp.asarray(X_valid, dtype=jnp.float32)

    N_train = len(y_train)
    optimizer = _build_adamw_optimizer(
        net, N_train, batch_size, epochs, lr, weight_decay,
        lr_schedule=lr_schedule, lr_min_ratio=lr_min_ratio, lr_decay_epochs=lr_decay_epochs,
    )
    best_val_loss = 9999.0
    best_state = None
    best_epoch = 0
    wait = 0

    for epoch in range(1, epochs + 1):
        perm = np.random.permutation(N_train)
        Xs, ys = _shuffle_epoch_arrays(perm, X_tr_arr, y_train_jax)
        for s in range(0, N_train, batch_size):
            e = min(s + batch_size, N_train)
            train_step_stl_weighted(net, optimizer, Xs[s:e], ys[s:e], pos_weight=pos_weight)

        val_loss = eval_loss_stl(net, X_va_arr, y_valid, batch_size=1024)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = jax.tree.map(jnp.array, nnx.state(net))
            best_epoch = epoch
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    if best_state is not None:
        nnx.update(net, best_state)

    return net, best_epoch


def train_single_seed_mlp_stl(
    seed: int,
    data: Dict[str, np.ndarray],
    epochs: int = 100,
    batch_size: int = 512,
    lr: float = 5e-4,
    weight_decay: float = 0.1,
    patience: int = 20,
    dropout_rate: float = 0.5,
    lr_schedule: str = "constant",
    lr_min_ratio: float = 0.05,
    lr_decay_epochs: Optional[int] = None,
    verbose: bool = True,
    compute_ece: bool = False,
) -> Tuple[Dict[str, float], Tuple[model.HybridCreditModel_STL, model.HybridCreditModel_STL]]:
    t_start = time.time()
    X_train = data["X_train"]
    X_valid = data["X_valid"]
    X_te_arr = jnp.asarray(data["X_test"], dtype=jnp.float32)

    # 1. 独立训练 MOB3 模型 (依据 notebook 设置 pos_weight=1.0)
    net_mob3, best_ep_3 = train_single_mlp_stl(
        "MOB3", X_train, data["y_train_mob3"], X_valid, data["y_valid_mob3"],
        seed=seed, epochs=epochs, batch_size=batch_size, lr=lr, weight_decay=weight_decay,
        patience=patience, pos_weight=1, dropout_rate=dropout_rate,
        lr_schedule=lr_schedule, lr_min_ratio=lr_min_ratio, lr_decay_epochs=lr_decay_epochs
    )
    p3_test = predict_proba_stl(net_mob3, X_te_arr)

    # 2. 独立训练 MOB6 模型 (依据 notebook 设置 pos_weight=1.0)
    net_mob6, best_ep_6 = train_single_mlp_stl(
        "MOB6", X_train, data["y_train_mob6"], X_valid, data["y_valid_mob6"],
        seed=seed, epochs=epochs, batch_size=batch_size, lr=lr, weight_decay=weight_decay,
        patience=patience, pos_weight=1, dropout_rate=dropout_rate,
        lr_schedule=lr_schedule, lr_min_ratio=lr_min_ratio, lr_decay_epochs=lr_decay_epochs
    )
    p6_test = predict_proba_stl(net_mob6, X_te_arr)

    # 3. 计算指标 (含 raw 与 post-hoc 修正)
    metrics = compute_standard_eval_metrics(p3_test, p6_test, data["y_test_mob3"], data["y_test_mob6"], compute_rectified=True, compute_ece=compute_ece)
    train_time = time.time() - t_start
    metrics["seed"] = seed
    metrics["best_ep_mob3"] = best_ep_3
    metrics["best_ep_mob6"] = best_ep_6
    metrics["best_epoch"] = max(best_ep_3, best_ep_6)
    metrics["train_time_sec"] = train_time

    if verbose:
        print(f"  ✓ [Seed {seed:4d}] 完成 (耗时 {train_time:.1f}s): "
              f"MOB6 AUC={metrics['auc_mob6']:.4f} (修: {metrics['auc_mob6_rect']:.4f}) | "
              f"MOB3 AUC={metrics['auc_mob3']:.4f} | "
              f"VR={metrics['vr_pct']:.2f}%")
        _print_ece_metrics_if_present(metrics)

    return metrics, (net_mob3, net_mob6)


def run_10_seeds_mlp_stl(
    seeds: Optional[List[int]] = None,
    epochs: int = 100,
    batch_size: int = 512,
    lr: float = 5e-4,
    weight_decay: float = 0.1,
    patience: int = 20,
    dropout_rate: float = 0.5,
    lr_schedule: str = "constant",
    lr_min_ratio: float = 0.05,
    lr_decay_epochs: Optional[int] = None,
    return_best_model: bool = False,
    dataset: str = "lending_club",
    data: Optional[Dict[str, np.ndarray]] = None,
    compute_ece: bool = False,
) -> Union[Tuple[pd.DataFrame, Dict[str, Dict[str, float]]], Tuple[pd.DataFrame, Dict[str, Dict[str, float]], Any, Dict[str, np.ndarray]]]:
    if seeds is None:
        seeds = [42, 100, 2024, 777, 999, 200, 300, 400, 500, 600]

    ds = normalize_dataset_name(dataset)
    print("=" * 90)
    print(f"🚀 开始 MLP (STL 双期独立单任务网络) 训练评估 [{ds}] (Seeds: {seeds})")
    print("=" * 90)

    data = _resolve_data(dataset=ds, data=data)
    dev_data = to_device_arrays(data)
    results = []
    best_models = None
    best_loss = 9999.0

    for idx, seed in enumerate(seeds, 1):
        print(f"\n[{idx}/{len(seeds)}] 正在运行 Seed = {seed} ...")
        res, trained_nets = train_single_seed_mlp_stl(
            seed=seed, data=dev_data, epochs=epochs, batch_size=batch_size, lr=lr,
            weight_decay=weight_decay, patience=patience, dropout_rate=dropout_rate,
            lr_schedule=lr_schedule, lr_min_ratio=lr_min_ratio, lr_decay_epochs=lr_decay_epochs,
            verbose=True, compute_ece=compute_ece,
        )
        results.append(res)
        cur_loss = res["loss_mob3"] + res["loss_mob6"]
        if best_models is None or cur_loss < best_loss:
            best_loss = cur_loss
            best_models = trained_nets

    df_results = pd.DataFrame(results)
    stats_summary = compute_stats_summary(df_results, has_rectified=True)
    print_experiment_summary("MLP (STL)", df_results, stats_summary, has_rectified=True)

    if return_best_model:
        return df_results, stats_summary, best_models, data
    return df_results, stats_summary


# ====================================================================
# 4. HistGBDT (双期独立 GBDT 模型、超参数调优 + Post-hoc 修正)
# ====================================================================

# 默认最优参数 (严格来源于 read_lend.ipynb Cell 18/21 100-iter 随机搜索最优配置)
HGBDT_PARAMS_MOB3 = {
    "l2_regularization": 11.1559,
    "learning_rate": 0.05,
    "max_depth": 6,
    "max_features": 0.6,
    "max_iter": 500,
    "min_samples_leaf": 10,
    "n_iter_no_change": 20
}

HGBDT_PARAMS_MOB6 = {
    "l2_regularization": 84.772,
    "learning_rate": 0.05,
    "max_depth": 6,
    "max_features": 0.8,
    "max_iter": 500,
    "min_samples_leaf": 100,
    "n_iter_no_change": 20
}


def load_saved_hgbdt_params(dataset: str = "lending_club", verbose: bool = False) -> bool:
    """
    若本地存在对应数据集的持久化调优参数文件，则自动热载入。
    """
    json_path = _hgbdt_params_path(dataset)
    if os.path.exists(json_path):
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                saved = json.load(f)
                loaded_keys = []
                if "hgbdt_best_params_mob3" in saved:
                    HGBDT_PARAMS_MOB3.update(saved["hgbdt_best_params_mob3"])
                    loaded_keys.append("MOB3")
                elif "hgbdt_best_params_mob2" in saved:
                    HGBDT_PARAMS_MOB3.update(saved["hgbdt_best_params_mob2"])
                    loaded_keys.append("MOB3(legacy mob2)")
                if "hgbdt_best_params_mob6" in saved:
                    HGBDT_PARAMS_MOB6.update(saved["hgbdt_best_params_mob6"])
                    loaded_keys.append("MOB6")
                if verbose:
                    print(f"📄 已成功从配置文件加载 HistGBDT 最优超参数: {json_path} (目标: {loaded_keys})")
                return True
        except Exception as e:
            if verbose:
                print(f"⚠️ 读取 {json_path} 异常: {e}，将使用内置默认调优参数")
            pass
    elif verbose:
        print(f"ℹ️ 未发现持久化配置文件 {json_path}，使用内置默认调优参数")
    return False

load_saved_hgbdt_params(verbose=False)


class RoundedLogUniform:
    """对数均匀分布采样辅助类 (RandomizedSearchCV 专用)"""
    def __init__(self, a: float, b: float, decimals: int = 4):
        self.dist = loguniform(a, b)
        self.decimals = decimals

    def rvs(self, size: Optional[int] = None, random_state: Optional[int] = None):
        vals = self.dist.rvs(size=size, random_state=random_state)
        return np.round(vals, self.decimals)


class HistGBDTWithValSet(HistGradientBoostingClassifier):
    """
    带验证集注入的 HistGradientBoostingClassifier 包装类:
    在 RandomizedSearchCV 每次采样评估时，自动将验证集注入底层 fit(..., X_val=..., y_val=...)，
    使得超参数搜索阶段各候选模型均严格执行验证集早停截断 (Early Stopping)。
    ★ 具备跨进程支持: 通过系统级共享文件向 loky 多进程并发 worker 安全同步验证集数据。
    """
    _val_X = None
    _val_y = None

    @classmethod
    def get_val_data(cls):
        if cls._val_X is not None and cls._val_y is not None:
            return cls._val_X, cls._val_y
        cache_path = os.environ.get("_HGBDT_VAL_CACHE")
        if cache_path and os.path.exists(cache_path):
            try:
                loaded = np.load(cache_path)
                cls._val_X = loaded["X_val"]
                cls._val_y = loaded["y_val"]
                return cls._val_X, cls._val_y
            except Exception:
                pass
        return None, None

    def __init__(
        self,
        *,
        loss='log_loss',
        learning_rate=0.1,
        max_iter=100,
        max_leaf_nodes=31,
        max_depth=None,
        min_samples_leaf=20,
        l2_regularization=0.0,
        max_features=1.0,
        max_bins=255,
        categorical_features='from_dtype',
        monotonic_cst=None,
        interaction_cst=None,
        warm_start=False,
        early_stopping='auto',
        scoring='loss',
        validation_fraction=0.1,
        n_iter_no_change=20,
        tol=1e-07,
        verbose=0,
        random_state=None,
        class_weight=None
    ):
        super().__init__(
            loss=loss,
            learning_rate=learning_rate,
            max_iter=max_iter,
            max_leaf_nodes=max_leaf_nodes,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            l2_regularization=l2_regularization,
            max_features=max_features,
            max_bins=max_bins,
            categorical_features=categorical_features,
            monotonic_cst=monotonic_cst,
            interaction_cst=interaction_cst,
            warm_start=warm_start,
            early_stopping=early_stopping,
            scoring=scoring,
            validation_fraction=validation_fraction,
            n_iter_no_change=n_iter_no_change,
            tol=tol,
            verbose=verbose,
            random_state=random_state,
            class_weight=class_weight,
        )

    def fit(self, X, y, sample_weight=None):
        val_x, val_y = self.get_val_data()
        if val_x is not None and val_y is not None:
            return super().fit(
                X, y,
                sample_weight=sample_weight,
                X_val=val_x,
                y_val=val_y
            )
        return super().fit(X, y, sample_weight=sample_weight)


def tune_single_hist_gbdt_task(
    task_name: str,
    data: Optional[Dict[str, np.ndarray]] = None,
    n_iter: int = 100,
    seed: int = 42,
    n_jobs: int = -1,
    verbose: int = 1,
    dataset: str = "lending_club",
) -> Dict[str, Any]:
    """
    针对单个期别任务 (MOB3 或 MOB6) 执行 HistGBDT 随机搜索超参数调优 (验证集早停截断)
    """
    task = task_name.upper()
    data = _resolve_data(dataset=dataset, data=data)

    X_train = data["X_train"]
    X_valid = data["X_valid"]
    X_test = data["X_test"]

    if task == "MOB3":
        y_train = data["y_train_mob3"]
        y_valid = data["y_valid_mob3"]
        y_test = data["y_test_mob3"]
    elif task == "MOB6":
        y_train = data["y_train_mob6"]
        y_valid = data["y_valid_mob6"]
        y_test = data["y_test_mob6"]
    else:
        raise ValueError(f"未知任务: {task_name}，仅支持 'MOB3' 或 'MOB6'")

    print("\n" + "=" * 85)
    print(f"🎯 开始 HistGBDT 超参数随机搜索调优 [{task}] (n_iter={n_iter}, seed={seed})")
    print(f"• 样本规模: 训练集={len(X_train):,}, 验证集={len(X_valid):,}, 测试集={len(X_test):,}")
    print("=" * 85)

    # 1. 采用 PredefinedSplit 固定验证集策略 (训练集为 -1，验证集为 0)
    X_all = np.concatenate([X_train, X_valid], axis=0)
    y_all = np.concatenate([y_train, y_valid], axis=0)
    test_fold = np.concatenate([
        -np.ones(len(X_train), dtype=np.int32),
        np.zeros(len(X_valid), dtype=np.int32)
    ])
    ps = PredefinedSplit(test_fold)

    # 2. 注入外部验证集供 wrapper 内部做早停 (通过临时缓存文件支持多进程 loky 安全共享)
    HistGBDTWithValSet._val_X = X_valid
    HistGBDTWithValSet._val_y = y_valid
    val_cache_file = os.path.join(tempfile.gettempdir(), f"hgbdt_val_cache_{task}_{os.getpid()}.npz")
    np.savez(val_cache_file, X_val=X_valid, y_val=y_valid)
    os.environ["_HGBDT_VAL_CACHE"] = val_cache_file

    # 3. 参数搜索空间 (严格复现 read_lend.ipynb Cell 18/21 配置)
    hgbdt_param_dist = {
        'max_iter':           [500],
        'learning_rate':      [0.01, 0.05],
        'max_depth':          [3, 4, 5, 6, 7, 8],
        'min_samples_leaf':   [10, 20, 50, 100],
        'l2_regularization':  RoundedLogUniform(1e-3, 100.0, decimals=4),
        'max_features':       [0.6, 0.7, 0.8, 0.9, 1.0],
        'n_iter_no_change':   [20],
    }

    base_estimator = HistGBDTWithValSet(
        random_state=seed,
        early_stopping=True,
        validation_fraction=None,
    )

    random_search = RandomizedSearchCV(
        estimator=base_estimator,
        param_distributions=hgbdt_param_dist,
        n_iter=n_iter,
        scoring='neg_log_loss',
        cv=ps,
        verbose=verbose,
        n_jobs=n_jobs,
        random_state=seed,
        refit=False,
    )

    t0 = time.time()
    try:
        random_search.fit(X_all, y_all)
    finally:
        # 4. 清理类变量与临时共享缓存，防止内存泄露
        HistGBDTWithValSet._val_X = None
        HistGBDTWithValSet._val_y = None
        if os.environ.get("_HGBDT_VAL_CACHE") == val_cache_file:
            os.environ.pop("_HGBDT_VAL_CACHE", None)
        if os.path.exists(val_cache_file):
            try:
                os.remove(val_cache_file)
            except Exception:
                pass
    search_time = time.time() - t0

    best_params = random_search.best_params_.copy()
    best_loss = -random_search.best_score_

    print("\n" + "-" * 85)
    print(f"✅ [{task}] 超参数搜索完成 (耗时 {search_time:.1f}s, 最优验证集 LogLoss={best_loss:.5f})")
    print("🏆 最优超参数组合:")
    for k, v in best_params.items():
        print(f"   • {k}: {v}")

    # Top-10 候选超参评估表
    results_df = pd.DataFrame(random_search.cv_results_).sort_values('rank_test_score')
    cols_show = [
        'rank_test_score', 'mean_test_score', 'param_learning_rate',
        'param_max_depth', 'param_min_samples_leaf', 'param_l2_regularization', 'param_max_features'
    ]
    cols_exist = [c for c in cols_show if c in results_df.columns]
    print(f"\n📊 [{task}] Top-10 候选超参评估表:")
    print(results_df[cols_exist].head(10).to_string(index=False))

    # 5. 用最优参数在全训练集重新训练并在三集上验证
    best_gbdt = HistGradientBoostingClassifier(
        random_state=seed,
        **best_params,
        early_stopping=True,
        validation_fraction=None,
    )
    best_gbdt.fit(X_train, y_train, X_val=X_valid, y_val=y_valid)

    p_tr = best_gbdt.predict_proba(X_train)[:, 1]
    p_va = best_gbdt.predict_proba(X_valid)[:, 1]
    p_te = best_gbdt.predict_proba(X_test)[:, 1]

    auc_tr, ks_tr = common.compute_metrics_cpu(p_tr, y_train)
    auc_va, ks_va = common.compute_metrics_cpu(p_va, y_valid)
    auc_te, ks_te = common.compute_metrics_cpu(p_te, y_test)

    loss_tr = float(log_loss(y_train, np.clip(p_tr, 1e-15, 1 - 1e-15)))
    loss_va = float(log_loss(y_valid, np.clip(p_va, 1e-15, 1 - 1e-15)))
    loss_te = float(log_loss(y_test, np.clip(p_te, 1e-15, 1 - 1e-15)))

    print(f"\n📈 [{task}] 最优模型三集综合评估 (Actual Iterations = {best_gbdt.n_iter_}):")
    print(f"{'数据集':<12} {'AUC':>10} {'KS':>10} {'LogLoss':>12}")
    print(f"{'-'*48}")
    print(f"{'训练集':<12} {auc_tr:>10.4f} {ks_tr:>10.4f} {loss_tr:>12.5f}")
    print(f"{'验证集':<12} {auc_va:>10.4f} {ks_va:>10.4f} {loss_va:>12.5f}")
    print(f"{'测试集':<12} {auc_te:>10.4f} {ks_te:>10.4f} {loss_te:>12.5f}")
    print("=" * 85 + "\n")

    return best_params


def tune_hist_gbdt(
    task: str = "both",
    n_iter: int = 100,
    seed: int = 42,
    n_jobs: int = -1,
    save_json: bool = True,
    dataset: str = "lending_club",
    data: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    HistGBDT 自动化超参数调优入口函数 (支持 MOB3、MOB6 或两者全部寻优并自动持久化)
    """
    ds = normalize_dataset_name(dataset)
    data = _resolve_data(dataset=ds, data=data)
    best_results = {}
    task_lower = task.lower().strip()

    if task_lower in ["mob3", "both"]:
        params_mob3 = tune_single_hist_gbdt_task("MOB3", data=data, n_iter=n_iter, seed=seed, n_jobs=n_jobs, dataset=ds)
        best_results["hgbdt_best_params_mob3"] = params_mob3
        HGBDT_PARAMS_MOB3.update(params_mob3)

    if task_lower in ["mob6", "both"]:
        params_mob6 = tune_single_hist_gbdt_task("MOB6", data=data, n_iter=n_iter, seed=seed, n_jobs=n_jobs, dataset=ds)
        best_results["hgbdt_best_params_mob6"] = params_mob6
        HGBDT_PARAMS_MOB6.update(params_mob6)

    if save_json:
        json_path = _hgbdt_params_path(ds)
        to_save = {
            "hgbdt_best_params_mob3": HGBDT_PARAMS_MOB3,
            "hgbdt_best_params_mob6": HGBDT_PARAMS_MOB6,
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(to_save, f, indent=4, ensure_ascii=False)
        print(f"💾 最优超参数已持久化保存至: {json_path}")

    return best_results


def train_single_seed_hist_gbdt(
    seed: int,
    data: Dict[str, np.ndarray],
    params_mob3: Optional[Dict[str, Any]] = None,
    params_mob6: Optional[Dict[str, Any]] = None,
    verbose: bool = True,
    compute_ece: bool = False,
) -> Tuple[Dict[str, float], Tuple[HistGradientBoostingClassifier, HistGradientBoostingClassifier]]:
    t_start = time.time()
    X_train = data["X_train"]
    X_valid = data["X_valid"]
    X_test = data["X_test"]
    y_tr_3 = data["y_train_mob3"]
    y_va_3 = data["y_valid_mob3"]
    y_te_3 = data["y_test_mob3"]
    y_tr_6 = data["y_train_mob6"]
    y_va_6 = data["y_valid_mob6"]
    y_te_6 = data["y_test_mob6"]

    cfg_mob3 = params_mob3 if params_mob3 is not None else HGBDT_PARAMS_MOB3
    cfg_mob6 = params_mob6 if params_mob6 is not None else HGBDT_PARAMS_MOB6

    # ---- A. 训练 MOB3 模型 (验证集早停) ----
    model_mob3 = HistGradientBoostingClassifier(
        random_state=seed,
        **cfg_mob3,
        early_stopping=True,
        validation_fraction=None,
    )
    model_mob3.fit(X_train, y_tr_3, X_val=X_valid, y_val=y_va_3)
    p3_test = model_mob3.predict_proba(X_test)[:, 1]

    # ---- B. 训练 MOB6 模型 (验证集早停) ----
    model_mob6 = HistGradientBoostingClassifier(
        random_state=seed,
        **cfg_mob6,
        early_stopping=True,
        validation_fraction=None,
    )
    model_mob6.fit(X_train, y_tr_6, X_val=X_valid, y_val=y_va_6)
    p6_test = model_mob6.predict_proba(X_test)[:, 1]

    # ---- C. 计算指标 (含 raw 与 post-hoc 修正) ----
    metrics = compute_standard_eval_metrics(p3_test, p6_test, y_te_3, y_te_6, compute_rectified=True, compute_ece=compute_ece)
    train_time = time.time() - t_start
    metrics["seed"] = seed
    metrics["iter_mob3"] = model_mob3.n_iter_
    metrics["iter_mob6"] = model_mob6.n_iter_
    metrics["best_epoch"] = max(model_mob3.n_iter_, model_mob6.n_iter_)
    metrics["train_time_sec"] = train_time

    if verbose:
        print(f"  ✓ [Seed {seed:4d}] 完成 (耗时 {train_time:.1f}s, Iter3={model_mob3.n_iter_}, Iter6={model_mob6.n_iter_}): "
              f"MOB6 AUC={metrics['auc_mob6']:.4f} (修: {metrics['auc_mob6_rect']:.4f}) | "
              f"MOB3 AUC={metrics['auc_mob3']:.4f} | "
              f"VR={metrics['vr_pct']:.2f}%")
        _print_ece_metrics_if_present(metrics)

    return metrics, (model_mob3, model_mob6)


def run_10_seeds_hist_gbdt(
    seeds: Optional[List[int]] = None,
    params_mob3: Optional[Dict[str, Any]] = None,
    params_mob6: Optional[Dict[str, Any]] = None,
    return_best_model: bool = False,
    dataset: str = "lending_club",
    data: Optional[Dict[str, np.ndarray]] = None,
    compute_ece: bool = False,
) -> Union[Tuple[pd.DataFrame, Dict[str, Dict[str, float]]], Tuple[pd.DataFrame, Dict[str, Dict[str, float]], Any, Dict[str, np.ndarray]]]:
    if seeds is None:
        seeds = [42, 100, 2024, 777, 999, 200, 300, 400, 500, 600]

    ds = normalize_dataset_name(dataset)
    print("=" * 90)
    print(f"🚀 开始 HistGBDT (双期独立梯度提升树) 训练评估 [{ds}] (Seeds: {seeds})")
    if params_mob3 is None and params_mob6 is None:
        load_saved_hgbdt_params(dataset=ds, verbose=True)
    cfg_mob3 = params_mob3 if params_mob3 is not None else HGBDT_PARAMS_MOB3
    cfg_mob6 = params_mob6 if params_mob6 is not None else HGBDT_PARAMS_MOB6
    print(f"• MOB3 训练超参数: {cfg_mob3}")
    print(f"• MOB6 训练超参数: {cfg_mob6}")
    print("=" * 90)

    data = _resolve_data(dataset=ds, data=data)
    results = []
    best_models = None
    best_loss = 9999.0

    for idx, seed in enumerate(seeds, 1):
        print(f"\n[{idx}/{len(seeds)}] 正在运行 Seed = {seed} ...")
        res, trained_nets = train_single_seed_hist_gbdt(
            seed=seed, data=data, params_mob3=params_mob3, params_mob6=params_mob6, verbose=True, compute_ece=compute_ece
        )
        results.append(res)
        cur_loss = res["loss_mob3"] + res["loss_mob6"]
        if best_models is None or cur_loss < best_loss:
            best_loss = cur_loss
            best_models = trained_nets

    df_results = pd.DataFrame(results)
    stats_summary = compute_stats_summary(df_results, has_rectified=True)
    print_experiment_summary("HistGBDT", df_results, stats_summary, has_rectified=True)

    if return_best_model:
        return df_results, stats_summary, best_models, data
    return df_results, stats_summary


# ====================================================================
# 5. NnetSurvival (离散时间生存模型, Gensheimer et al. PeerJ 2019)
# ====================================================================

@nnx.jit
def train_step_surv(net: model.NnetSurvival, optimizer: nnx.Optimizer, batch_x: jax.Array, y2: jax.Array, y6: jax.Array):
    def loss_fn(m):
        logit_h1, logit_h2, _, _ = m(batch_x, training=True)
        loss_h1 = optax.sigmoid_binary_cross_entropy(logit_h1, y2)
        loss_h2 = optax.sigmoid_binary_cross_entropy(logit_h2, y6)
        surv_mask = 1.0 - y2
        loss = jnp.mean(loss_h1 + surv_mask * loss_h2)
        return loss

    loss, grads = nnx.value_and_grad(loss_fn)(net)
    optimizer.update(net, grads)
    return loss


@nnx.jit
def eval_forward_surv(net: model.NnetSurvival, batch_x: jax.Array, y2: jax.Array, y6: jax.Array):
    logit_h1, logit_h2, p_mob3, p_mob6 = net(batch_x, training=False)
    loss_h1 = optax.sigmoid_binary_cross_entropy(logit_h1, y2)
    loss_h2 = optax.sigmoid_binary_cross_entropy(logit_h2, y6)
    surv_mask = 1.0 - y2
    total_loss = jnp.mean(loss_h1 + surv_mask * loss_h2)
    return total_loss, p_mob3, p_mob6


def evaluate_surv_loss(net: model.NnetSurvival, X: Union[np.ndarray, jax.Array], y2: jax.Array, y6: jax.Array, eval_bs: int = 1024) -> float:
    N = len(y6)
    total_loss_sum = 0.0
    for s in range(0, N, eval_bs):
        e = min(s + eval_bs, N)
        b_loss, _, _ = eval_forward_surv(net, X[s:e], y2[s:e], y6[s:e])
        total_loss_sum += float(b_loss) * (e - s)
    return total_loss_sum / N


def evaluate_surv_test(net: model.NnetSurvival, X: Union[np.ndarray, jax.Array], y2: np.ndarray, y6: np.ndarray, eval_bs: int = 1024, compute_ece: bool = False) -> Dict[str, float]:
    N = len(y6)
    p2_all, p6_all = [], []
    for s in range(0, N, eval_bs):
        e = min(s + eval_bs, N)
        _, p2, p6 = eval_forward_surv(net, X[s:e], jnp.asarray(y2[s:e]), jnp.asarray(y6[s:e]))
        p2_all.append(np.asarray(p2.reshape(-1)))
        p6_all.append(np.asarray(p6.reshape(-1)))

    p2 = np.concatenate(p2_all)
    p6 = np.concatenate(p6_all)
    # 生存模型具有理论保单调性，使用 1e-6 滤除浮点精度误差
    return compute_standard_eval_metrics(p2, p6, y2, y6, compute_rectified=False, eps_vr=1e-6, compute_ece=compute_ece)


def train_single_seed_nnet_survival(
    seed: int,
    data: Dict[str, np.ndarray],
    epochs: int = 100,
    batch_size: int = 512,
    lr: float = 5e-4,
    weight_decay: float = 0.1,
    patience: int = 20,
    dropout_rate: float = 0.5,
    lr_schedule: str = "constant",
    lr_min_ratio: float = 0.05,
    lr_decay_epochs: Optional[int] = None,
    verbose: bool = True,
    compute_ece: bool = False,
) -> Tuple[Dict[str, float], model.NnetSurvival]:
    np.random.seed(seed)
    rngs = nnx.Rngs(seed)

    X_tr_arr = jnp.asarray(data["X_train"], dtype=jnp.float32)
    y_train_3 = jnp.asarray(data["y_train_mob3"], dtype=jnp.float32)
    y_train_6 = jnp.asarray(data["y_train_mob6"], dtype=jnp.float32)
    X_va_arr = jnp.asarray(data["X_valid"], dtype=jnp.float32)
    y_valid_3 = jnp.asarray(data["y_valid_mob3"], dtype=jnp.float32)
    y_valid_6 = jnp.asarray(data["y_valid_mob6"], dtype=jnp.float32)
    X_te_arr = jnp.asarray(data["X_test"], dtype=jnp.float32)
    y_test_3 = data["y_test_mob3"]
    y_test_6 = data["y_test_mob6"]

    net = model.NnetSurvival(
        rngs=rngs,
        num_static_features=X_tr_arr.shape[1],
        shared_hidden=128,
        head_hidden=64,
        dropout_rate=dropout_rate
    )
    N_train = len(y_train_6)
    optimizer = _build_adamw_optimizer(
        net, N_train, batch_size, epochs, lr, weight_decay,
        lr_schedule=lr_schedule, lr_min_ratio=lr_min_ratio, lr_decay_epochs=lr_decay_epochs,
    )
    best_val_loss = 9999.0
    best_state = None
    best_epoch = 0
    wait = 0
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        perm = np.random.permutation(N_train)
        Xs, y2s, y6s = _shuffle_epoch_arrays(perm, X_tr_arr, y_train_3, y_train_6)
        for s in range(0, N_train, batch_size):
            e = min(s + batch_size, N_train)
            train_step_surv(net, optimizer, Xs[s:e], y2s[s:e], y6s[s:e])

        val_loss = evaluate_surv_loss(net, X_va_arr, y_valid_3, y_valid_6)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = jax.tree.map(jnp.array, nnx.state(net))
            best_epoch = epoch
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    if best_state is not None:
        nnx.update(net, best_state)

    train_time = time.time() - t_start
    test_metrics = evaluate_surv_test(net, X_te_arr, y_test_3, y_test_6, compute_ece=compute_ece)
    test_metrics["seed"] = seed
    test_metrics["best_epoch"] = best_epoch
    test_metrics["train_time_sec"] = train_time

    if verbose:
        print(f"  ✓ [Seed {seed:4d}] 完成 (耗时 {train_time:.1f}s, Best Epoch {best_epoch}): "
              f"MOB6 AUC={test_metrics['auc_mob6']:.4f}, KS={test_metrics['ks_mob6']:.4f} | "
              f"MOB3 AUC={test_metrics['auc_mob3']:.4f}, KS={test_metrics['ks_mob3']:.4f} | "
              f"VR={test_metrics['vr_pct']:.2f}%")
        _print_ece_metrics_if_present(test_metrics)

    return test_metrics, net


def run_10_seeds_nnet_survival(
    seeds: Optional[List[int]] = None,
    epochs: int = 100,
    batch_size: int = 512,
    lr: float = 5e-4,
    weight_decay: float = 0.1,
    patience: int = 20,
    dropout_rate: float = 0.5,
    lr_schedule: str = "constant",
    lr_min_ratio: float = 0.05,
    lr_decay_epochs: Optional[int] = None,
    return_best_model: bool = False,
    dataset: str = "lending_club",
    data: Optional[Dict[str, np.ndarray]] = None,
    compute_ece: bool = False,
) -> Union[Tuple[pd.DataFrame, Dict[str, Dict[str, float]]], Tuple[pd.DataFrame, Dict[str, Dict[str, float]], model.NnetSurvival, Dict[str, np.ndarray]]]:
    if seeds is None:
        seeds = [42, 100, 2024, 777, 999, 200, 300, 400, 500, 600]

    ds = normalize_dataset_name(dataset)
    print("=" * 90)
    print(f"🚀 开始 NnetSurvival (离散时间生存模型) 训练评估 [{ds}] (Seeds: {seeds})")
    print("=" * 90)

    data = _resolve_data(dataset=ds, data=data)
    dev_data = to_device_arrays(data)
    results = []
    best_model = None
    best_loss = 9999.0

    for idx, seed in enumerate(seeds, 1):
        print(f"\n[{idx}/{len(seeds)}] 正在运行 Seed = {seed} ...")
        res, trained_net = train_single_seed_nnet_survival(
            seed=seed, data=dev_data, epochs=epochs, batch_size=batch_size, lr=lr,
            weight_decay=weight_decay, patience=patience,
            dropout_rate=dropout_rate, lr_schedule=lr_schedule, lr_min_ratio=lr_min_ratio,
            lr_decay_epochs=lr_decay_epochs, verbose=True, compute_ece=compute_ece,
        )
        results.append(res)
        cur_loss = res["loss_mob3"] + res["loss_mob6"]
        if best_model is None or cur_loss < best_loss:
            best_loss = cur_loss
            best_model = trained_net

    df_results = pd.DataFrame(results)
    stats_summary = compute_stats_summary(df_results, has_rectified=False)
    print_experiment_summary("NnetSurvival", df_results, stats_summary, has_rectified=False)

    if return_best_model:
        return df_results, stats_summary, best_model, data
    return df_results, stats_summary


# ====================================================================
# 6. TabMDualTargetNet (TabM 双目标模型, ICLR 2025)
# ====================================================================

@nnx.jit
def train_step_tabm(model_net: model.TabMDualTargetNet, optimizer: nnx.Optimizer, batch_x: jax.Array, y2: jax.Array, y6: jax.Array, w_reg: float = 0.0):
    def loss_fn(m):
        out = m(batch_x, training=True)
        loss2 = jnp.mean(optax.sigmoid_binary_cross_entropy(out["logits_mob3_k"], y2[:, None]))
        loss6 = jnp.mean(optax.sigmoid_binary_cross_entropy(out["logits_mob6_k"], y6[:, None]))
        reg_mono = jnp.mean(jax.nn.relu(out["p_mob3_k"] - out["p_mob6_k"]))
        return loss2 + loss6 + w_reg * reg_mono

    loss, grads = nnx.value_and_grad(loss_fn)(model_net)
    optimizer.update(model_net, grads)
    return loss


@nnx.jit
def eval_forward_tabm(model_net: model.TabMDualTargetNet, batch_x: jax.Array):
    out = model_net(batch_x, training=False)
    return out["pred_mob3"], out["pred_mob6"]


def evaluate_tabm_loss(model_net: model.TabMDualTargetNet, X: Union[np.ndarray, jax.Array], y2: jax.Array, y6: jax.Array, eval_bs: int = 1024) -> float:
    N = len(y6)
    total_loss = 0.0
    for s in range(0, N, eval_bs):
        e = min(s + eval_bs, N)
        bx = X[s:e]
        by2 = y2[s:e]
        by6 = y6[s:e]
        out = model_net(bx, training=False)
        l2 = jnp.mean(optax.sigmoid_binary_cross_entropy(out["logits_mob3_k"], by2[:, None]))
        l6 = jnp.mean(optax.sigmoid_binary_cross_entropy(out["logits_mob6_k"], by6[:, None]))
        total_loss += float(l2 + l6) * (e - s)
    return total_loss / N


def evaluate_tabm_test(model_net: model.TabMDualTargetNet, X: Union[np.ndarray, jax.Array], y2: np.ndarray, y6: np.ndarray, eval_bs: int = 1024, compute_ece: bool = False) -> Dict[str, float]:
    N = len(y6)
    p2_list, p6_list = [], []
    for s in range(0, N, eval_bs):
        e = min(s + eval_bs, N)
        p2_b, p6_b = eval_forward_tabm(model_net, X[s:e])
        p2_list.append(np.asarray(p2_b))
        p6_list.append(np.asarray(p6_b))

    p2 = np.concatenate(p2_list)
    p6 = np.concatenate(p6_list)
    return compute_standard_eval_metrics(p2, p6, y2, y6, compute_rectified=True, compute_ece=compute_ece)


def train_single_seed_tabm(
    seed: int,
    data: Dict[str, np.ndarray],
    bin_edges: np.ndarray,
    epochs: int = 100,
    batch_size: int = 512,
    lr: float = 5e-4,
    weight_decay: float = 0.1,
    patience: int = 20,
    w_reg: float = 0.0,
    dropout_rate: float = 0.5,
    lr_schedule: str = "constant",
    lr_min_ratio: float = 0.05,
    lr_decay_epochs: Optional[int] = None,
    verbose: bool = True,
    compute_ece: bool = False,
) -> Tuple[Dict[str, float], model.TabMDualTargetNet]:
    np.random.seed(seed)
    rngs = nnx.Rngs(seed)

    X_tr_arr = jnp.asarray(data["X_train"], dtype=jnp.float32)
    y_train_3 = jnp.asarray(data["y_train_mob3"], dtype=jnp.float32)
    y_train_6 = jnp.asarray(data["y_train_mob6"], dtype=jnp.float32)
    X_va_arr = jnp.asarray(data["X_valid"], dtype=jnp.float32)
    y_valid_3 = jnp.asarray(data["y_valid_mob3"], dtype=jnp.float32)
    y_valid_6 = jnp.asarray(data["y_valid_mob6"], dtype=jnp.float32)
    X_te_arr = jnp.asarray(data["X_test"], dtype=jnp.float32)
    y_test_3 = data["y_test_mob3"]
    y_test_6 = data["y_test_mob6"]

    net = model.TabMDualTargetNet(
        rngs=rngs,
        num_features=X_tr_arr.shape[1],
        d_hidden=128,
        n_layers=3,
        k=16,
        dropout_rate=dropout_rate,
        bin_edges=bin_edges
    )
    N_train = len(y_train_6)
    optimizer = _build_adamw_optimizer(
        net, N_train, batch_size, epochs, lr, weight_decay,
        lr_schedule=lr_schedule, lr_min_ratio=lr_min_ratio, lr_decay_epochs=lr_decay_epochs,
    )
    best_val_loss = 9999.0
    best_state = None
    best_epoch = 0
    wait = 0
    t_start = time.time()

    for epoch in range(epochs):
        perm = np.random.permutation(N_train)
        Xs, y2s, y6s = _shuffle_epoch_arrays(perm, X_tr_arr, y_train_3, y_train_6)
        for s in range(0, N_train, batch_size):
            e = min(s + batch_size, N_train)
            train_step_tabm(net, optimizer, Xs[s:e], y2s[s:e], y6s[s:e], w_reg=w_reg)

        val_loss = evaluate_tabm_loss(net, X_va_arr, y_valid_3, y_valid_6)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = jax.tree.map(jnp.array, nnx.state(net))
            best_epoch = epoch
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    if best_state is not None:
        nnx.update(net, best_state)

    train_time = time.time() - t_start
    test_metrics = evaluate_tabm_test(net, X_te_arr, y_test_3, y_test_6, compute_ece=compute_ece)
    test_metrics["seed"] = seed
    test_metrics["best_epoch"] = best_epoch
    test_metrics["train_time_sec"] = train_time

    if verbose:
        n_viol = int(test_metrics.get("violations_count", 0))
        n_tot = int(test_metrics.get("total_samples", len(y_test_6)))
        print(f"  ✓ Seed {seed} 完成 (耗时 {train_time:.1f}s, Best Epoch {best_epoch}):")
        print(f"    - MOB6: AUC = {test_metrics['auc_mob6']:.4f}, KS = {test_metrics['ks_mob6']:.4f}, LogLoss = {test_metrics['loss_mob6']:.5f}")
        print(f"    - MOB3: AUC = {test_metrics['auc_mob3']:.4f}, KS = {test_metrics['ks_mob3']:.4f}, LogLoss = {test_metrics['loss_mob3']:.5f}")
        print(f"    - 跨期单调违规率 P(MOB6) < P(MOB3): {test_metrics['vr_pct']:.2f}% ({n_viol:,}/{n_tot:,} 笔倒挂)")
        if "auc_mob6_rect" in test_metrics:
            print(f"    - Post-hoc 修正后 MOB6: AUC = {test_metrics['auc_mob6_rect']:.4f}, KS = {test_metrics['ks_mob6_rect']:.4f}, LogLoss = {test_metrics.get('loss_mob6_rect', test_metrics['loss_mob6']):.5f}")
        _print_ece_metrics_if_present(test_metrics)

    return test_metrics, net


def run_10_seeds_tabm(
    seeds: Optional[List[int]] = None,
    epochs: int = 100,
    batch_size: int = 512,
    lr: float = 5e-4,
    weight_decay: float = 0.1,
    patience: int = 20,
    w_reg: float = 0.0,
    dropout_rate: float = 0.5,
    lr_schedule: str = "constant",
    lr_min_ratio: float = 0.05,
    lr_decay_epochs: Optional[int] = None,
    return_best_model: bool = False,
    dataset: str = "lending_club",
    data: Optional[Dict[str, np.ndarray]] = None,
    compute_ece: bool = False,
) -> Union[Tuple[pd.DataFrame, Dict[str, Dict[str, float]]], Tuple[pd.DataFrame, Dict[str, Dict[str, float]], model.TabMDualTargetNet, Dict[str, np.ndarray]]]:
    if seeds is None:
        seeds = [42, 100, 2024, 777, 999, 200, 300, 400, 500, 600]

    ds = normalize_dataset_name(dataset)
    print("=" * 90)
    print(f"🚀 开始 TabM (双目标参数高效集成网络, ICLR 2025) 训练评估 [{ds}] (Seeds: {seeds})")
    print("=" * 90)

    data = _resolve_data(dataset=ds, data=data)
    bin_edges = common.compute_bin_edges(data["X_train"], n_bins=20)
    dev_data = to_device_arrays(data)

    results = []
    best_model = None
    best_loss = 9999.0

    for idx, seed in enumerate(seeds, 1):
        print(f"\n[{idx}/{len(seeds)}] 正在运行 Seed = {seed} ...")
        res, trained_net = train_single_seed_tabm(
            seed=seed, data=dev_data, bin_edges=bin_edges, epochs=epochs, batch_size=batch_size,
            lr=lr, weight_decay=weight_decay, patience=patience, w_reg=w_reg,
            dropout_rate=dropout_rate,
            lr_schedule=lr_schedule, lr_min_ratio=lr_min_ratio, lr_decay_epochs=lr_decay_epochs,
            verbose=True, compute_ece=compute_ece,
        )
        results.append(res)
        cur_loss = res["loss_mob3"] + res["loss_mob6"]
        if best_model is None or cur_loss < best_loss:
            best_loss = cur_loss
            best_model = trained_net

    df_results = pd.DataFrame(results)
    stats_summary = compute_stats_summary(df_results, has_rectified=True)
    print_experiment_summary("TabMDualTargetNet", df_results, stats_summary, has_rectified=True)

    if return_best_model:
        return df_results, stats_summary, best_model, data
    return df_results, stats_summary


# ====================================================================
# 7. PLE_MTL (渐进式分层抽取网络, Tang et al. RecSys 2020)
# ====================================================================

@nnx.jit
def train_step_ple(model_net: model.PLE_MTL, optimizer: nnx.Optimizer, batch_x: jax.Array, y2: jax.Array, y6: jax.Array, lambda_mono: float = 0.0):
    def loss_fn(m):
        logits_mob3, logits_mob6 = m(batch_x, training=True)
        loss6 = jnp.mean(optax.sigmoid_binary_cross_entropy(logits_mob6.squeeze(-1), y6))
        loss2 = jnp.mean(optax.sigmoid_binary_cross_entropy(logits_mob3.squeeze(-1), y2))
        pred_st = jax.nn.sigmoid(logits_mob3)
        pred_lt = jax.nn.sigmoid(logits_mob6)
        reg_loss = jnp.mean(jnp.maximum(0.0, pred_st - pred_lt))
        return loss6 + loss2 + lambda_mono * reg_loss

    loss, grads = nnx.value_and_grad(loss_fn)(model_net)
    optimizer.update(model_net, grads)
    return loss


@nnx.jit
def eval_forward_ple(model_net: model.PLE_MTL, batch_x: jax.Array):
    logits_mob3, logits_mob6 = model_net(batch_x, training=False)
    p_mob3 = jax.nn.sigmoid(logits_mob3).squeeze(-1)
    p_mob6 = jax.nn.sigmoid(logits_mob6).squeeze(-1)
    return p_mob3, p_mob6


def evaluate_ple(model_net: model.PLE_MTL, X: np.ndarray, y2: np.ndarray, y6: np.ndarray, eval_bs: int = 1024, compute_ece: bool = False) -> Tuple[float, Dict[str, float]]:
    N = len(y6)
    p2_list, p6_list = [], []
    for s in range(0, N, eval_bs):
        e = min(s + eval_bs, N)
        p2_b, p6_b = eval_forward_ple(model_net, X[s:e])
        p2_list.append(np.asarray(p2_b))
        p6_list.append(np.asarray(p6_b))

    p2 = np.concatenate(p2_list)
    p6 = np.concatenate(p6_list)
    metrics = compute_standard_eval_metrics(p2, p6, y2, y6, compute_rectified=False, compute_ece=compute_ece)
    total_loss = metrics["loss_mob3"] + metrics["loss_mob6"]
    return total_loss, metrics


def train_single_seed_ple(
    seed: int,
    data: Dict[str, np.ndarray],
    epochs: int = 100,
    batch_size: int = 512,
    lr: float = 5e-4,
    weight_decay: float = 0.1,
    patience: int = 20,
    lambda_mono: float = 0.0,
    dropout_rate: float = 0.5,
    lr_schedule: str = "constant",
    lr_min_ratio: float = 0.05,
    lr_decay_epochs: Optional[int] = None,
    verbose: bool = True,
    compute_ece: bool = False,
) -> Tuple[Dict[str, float], model.PLE_MTL]:
    np.random.seed(seed)
    rngs = nnx.Rngs(seed)

    X_tr_arr = jnp.asarray(data["X_train"], dtype=jnp.float32)
    y_train_3 = jnp.asarray(data["y_train_mob3"], dtype=jnp.float32)
    y_train_6 = jnp.asarray(data["y_train_mob6"], dtype=jnp.float32)
    X_va_arr = jnp.asarray(data["X_valid"], dtype=jnp.float32)
    y_valid_3 = jnp.asarray(data["y_valid_mob3"], dtype=jnp.float32)
    y_valid_6 = jnp.asarray(data["y_valid_mob6"], dtype=jnp.float32)
    X_te_arr = jnp.asarray(data["X_test"], dtype=jnp.float32)
    y_test_3 = data["y_test_mob3"]
    y_test_6 = data["y_test_mob6"]

    net = model.PLE_MTL(
        rngs=rngs,
        num_static_features=X_tr_arr.shape[1],
        expert_hidden=128,
        head_hidden=64,
        num_task1_experts=2,
        num_task2_experts=2,
        num_shared_experts=2,
        num_layers=1,
        dropout_rate=dropout_rate
    )
    N_train = len(y_train_6)
    optimizer = _build_adamw_optimizer(
        net, N_train, batch_size, epochs, lr, weight_decay,
        lr_schedule=lr_schedule, lr_min_ratio=lr_min_ratio, lr_decay_epochs=lr_decay_epochs,
    )
    best_val_loss = 9999.0
    best_state = None
    best_epoch = 0
    wait = 0
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        perm = np.random.permutation(N_train)
        Xs, y2s, y6s = _shuffle_epoch_arrays(perm, X_tr_arr, y_train_3, y_train_6)
        for s in range(0, N_train, batch_size):
            e = min(s + batch_size, N_train)
            train_step_ple(net, optimizer, Xs[s:e], y2s[s:e], y6s[s:e], lambda_mono=lambda_mono)

        val_loss, _ = evaluate_ple(net, X_va_arr, y_valid_3, y_valid_6)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = jax.tree.map(jnp.array, nnx.state(net))
            best_epoch = epoch
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    if best_state is not None:
        nnx.update(net, best_state)

    train_time = time.time() - t_start
    _, test_metrics = evaluate_ple(net, X_te_arr, y_test_3, y_test_6, compute_ece=compute_ece)
    test_metrics["seed"] = seed
    test_metrics["best_epoch"] = best_epoch
    test_metrics["train_time_sec"] = train_time

    if verbose:
        print(f"  ✓ [Seed {seed:4d}] 完成 (耗时 {train_time:.1f}s, Best Epoch {best_epoch}): "
              f"MOB6 AUC={test_metrics['auc_mob6']:.4f}, KS={test_metrics['ks_mob6']:.4f} | "
              f"MOB3 AUC={test_metrics['auc_mob3']:.4f}, KS={test_metrics['ks_mob3']:.4f} | "
              f"VR={test_metrics['vr_pct']:.2f}%")
        _print_ece_metrics_if_present(test_metrics)

    return test_metrics, net


def run_10_seeds_ple(
    seeds: Optional[List[int]] = None,
    epochs: int = 100,
    batch_size: int = 512,
    lr: float = 5e-4,
    weight_decay: float = 0.1,
    patience: int = 20,
    lambda_mono: float = 0.0,
    dropout_rate: float = 0.5,
    lr_schedule: str = "constant",
    lr_min_ratio: float = 0.05,
    lr_decay_epochs: Optional[int] = None,
    return_best_model: bool = False,
    dataset: str = "lending_club",
    data: Optional[Dict[str, np.ndarray]] = None,
    compute_ece: bool = False,
) -> Union[Tuple[pd.DataFrame, Dict[str, Dict[str, float]]], Tuple[pd.DataFrame, Dict[str, Dict[str, float]], model.PLE_MTL, Dict[str, np.ndarray]]]:
    if seeds is None:
        seeds = [42, 100, 2024, 777, 999, 200, 300, 400, 500, 600]

    ds = normalize_dataset_name(dataset)
    print("=" * 90)
    print(f"🚀 开始 PLE-MTL (Progressive Layered Extraction) 训练评估 [{ds}] (Seeds: {seeds})")
    print("=" * 90)

    data = _resolve_data(dataset=ds, data=data)
    dev_data = to_device_arrays(data)
    results = []
    best_model = None
    best_loss = 9999.0

    for idx, seed in enumerate(seeds, 1):
        print(f"\n[{idx}/{len(seeds)}] 正在运行 Seed = {seed} ...")
        res, trained_net = train_single_seed_ple(
            seed=seed, data=dev_data, epochs=epochs, batch_size=batch_size, lr=lr,
            weight_decay=weight_decay, patience=patience, lambda_mono=lambda_mono,
            dropout_rate=dropout_rate, lr_schedule=lr_schedule, lr_min_ratio=lr_min_ratio,
            lr_decay_epochs=lr_decay_epochs, verbose=True, compute_ece=compute_ece,
        )
        results.append(res)
        cur_loss = res["loss_mob3"] + res["loss_mob6"]
        if best_model is None or cur_loss < best_loss:
            best_loss = cur_loss
            best_model = trained_net

    df_results = pd.DataFrame(results)
    stats_summary = compute_stats_summary(df_results, has_rectified=False)
    print_experiment_summary("PLE-MTL", df_results, stats_summary, has_rectified=False)

    if return_best_model:
        return df_results, stats_summary, best_model, data
    return df_results, stats_summary


# ====================================================================
# 8. 统一调度入口与全模型 Benchmark 对比
# ====================================================================

MODEL_DISPATCHER = {
    "hard_monotonic": run_10_seeds_hard_monotonic,
    "HardMonotonicRiskNet": run_10_seeds_hard_monotonic,
    "base_mtl": run_10_seeds_base_mtl,
    "BaseMTL": run_10_seeds_base_mtl,
    "mlp_stl": run_10_seeds_mlp_stl,
    "MLP_STL": run_10_seeds_mlp_stl,
    "hist_gbdt": run_10_seeds_hist_gbdt,
    "HistGBDT": run_10_seeds_hist_gbdt,
    "nnet_survival": run_10_seeds_nnet_survival,
    "NnetSurvival": run_10_seeds_nnet_survival,
    "tabm": run_10_seeds_tabm,
    "TabMDualTargetNet": run_10_seeds_tabm,
    "ple_mtl": run_10_seeds_ple,
    "PLE_MTL": run_10_seeds_ple,
}


def run_model_experiment(
    model_name: str,
    seeds: Optional[List[int]] = None,
    epochs: int = 100,
    batch_size: int = 512,
    patience: int = 20,
    w_reg: float = 5.0,
    weight_decay: Optional[float] = None,
    w_orth: Optional[float] = None,
    dropout_rate: float = 0.5,
    lr_schedule: Optional[str] = None,
    lr_min_ratio: float = 0.05,
    lr_decay_epochs: Optional[int] = None,
    return_best_model: bool = False,
    dataset: str = "lending_club",
    data: Optional[Dict[str, np.ndarray]] = None,
    compute_ece: bool = False,
):
    """
    通用单模型实验运行入口
    """
    key = model_name.strip()
    if key not in MODEL_DISPATCHER:
        raise ValueError(f"未知模型名称: {model_name}，可选模型列表: {list(MODEL_DISPATCHER.keys())}")

    ds = normalize_dataset_name(dataset)
    fn = MODEL_DISPATCHER[key]
    if key in ["hist_gbdt", "HistGBDT"]:
        return fn(seeds=seeds, return_best_model=return_best_model, dataset=ds, data=data, compute_ece=compute_ece)

    common_kw: Dict[str, Any] = {
        "seeds": seeds,
        "epochs": epochs,
        "batch_size": batch_size,
        "patience": patience,
        "dropout_rate": dropout_rate,
        "lr_min_ratio": lr_min_ratio,
        "lr_decay_epochs": lr_decay_epochs,
        "return_best_model": return_best_model,
        "dataset": ds,
        "data": data,
        "compute_ece": compute_ece,
    }
    if lr_schedule is not None:
        common_kw["lr_schedule"] = lr_schedule
    if weight_decay is not None:
        common_kw["weight_decay"] = weight_decay
    if key in ["base_mtl", "BaseMTL"]:
        common_kw["w_reg"] = w_reg
    elif key in ["tabm", "TabMDualTargetNet"]:
        common_kw["w_reg"] = w_reg
    elif key in ["hard_monotonic", "HardMonotonicRiskNet"] and w_orth is not None:
        common_kw["w_orth"] = w_orth

    return fn(**common_kw)


def run_benchmark(
    model_names: Optional[List[str]] = None,
    seeds: Optional[List[int]] = None,
    epochs: int = 100,
    batch_size: int = 512,
    patience: int = 20,
    w_reg: float = 5.0,
    weight_decay: Optional[float] = None,
    w_orth: Optional[float] = None,
    dropout_rate: float = 0.5,
    lr_schedule: Optional[str] = None,
    lr_min_ratio: float = 0.05,
    lr_decay_epochs: Optional[int] = None,
    dataset: str = "lending_club",
    data: Optional[Dict[str, np.ndarray]] = None,
    return_per_seed: bool = False,
    compute_ece: bool = False,
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]]:
    """
    对多个基准模型运行自动化 Benchmark，输出顶刊论文综合对照大表
    """
    if model_names is None:
        model_names = [
            "HistGBDT",
            "MLP_STL",
            "BaseMTL",
            "PLE_MTL",
            "NnetSurvival",
            "TabMDualTargetNet",
            "HardMonotonicRiskNet",
        ]

    ds = normalize_dataset_name(dataset)
    data = _resolve_data(dataset=ds, data=data)

    summary_rows = []
    per_seed_results: Dict[str, pd.DataFrame] = {}
    print("\n" + "=" * 90)
    print(f"🏁 启动全模型对比 Benchmark [{ds}] (候选模型: {model_names})")
    print("=" * 90)

    for m_name in model_names:
        print(f"\n{'='*30} 正在评测模型: {m_name} ({ds}) {'='*30}")
        df_res, stats = run_model_experiment(
            m_name,
            seeds=seeds,
            epochs=epochs,
            batch_size=batch_size,
            patience=patience,
            w_reg=w_reg,
            weight_decay=weight_decay,
            w_orth=w_orth,
            dropout_rate=dropout_rate,
            lr_schedule=lr_schedule,
            lr_min_ratio=lr_min_ratio,
            lr_decay_epochs=lr_decay_epochs,
            return_best_model=False,
            dataset=ds,
            data=data,
            compute_ece=compute_ece,
        )
        per_seed_results[m_name] = df_res

        row = {
            "Model": m_name,
            "MOB3 AUC": f"{stats['auc_mob3']['mean']:.4f} ± {stats['auc_mob3']['std']:.4f}",
            "MOB3 KS": f"{stats['ks_mob3']['mean']:.4f} ± {stats['ks_mob3']['std']:.4f}",
            "MOB3 LogLoss": f"{stats['loss_mob3']['mean']:.5f} ± {stats['loss_mob3']['std']:.5f}",
            "MOB6 AUC": f"{stats['auc_mob6']['mean']:.4f} ± {stats['auc_mob6']['std']:.4f}",
            "MOB6 KS": f"{stats['ks_mob6']['mean']:.4f} ± {stats['ks_mob6']['std']:.4f}",
            "MOB6 LogLoss": f"{stats['loss_mob6']['mean']:.5f} ± {stats['loss_mob6']['std']:.5f}",
            "Violation Rate (VR)": f"{stats['vr_pct']['mean']:.2f}% ± {stats['vr_pct']['std']:.2f}%",
        }
        if compute_ece and "adaptive_ece_mob3" in stats:
            row.update({
                "MOB3 Adaptive ECE": f"{stats['adaptive_ece_mob3']['mean']:.5f} ± {stats['adaptive_ece_mob3']['std']:.5f}",
                "MOB3 Low-Decile ECE": f"{stats['lowest_decile_ece_mob3']['mean']:.5f} ± {stats['lowest_decile_ece_mob3']['std']:.5f}",
                "MOB6 Adaptive ECE": f"{stats['adaptive_ece_mob6']['mean']:.5f} ± {stats['adaptive_ece_mob6']['std']:.5f}",
                "MOB6 Low-Decile ECE": f"{stats['lowest_decile_ece_mob6']['mean']:.5f} ± {stats['lowest_decile_ece_mob6']['std']:.5f}",
            })
        summary_rows.append(row)

    df_benchmark = pd.DataFrame(summary_rows)
    print("\n\n" + "=" * 115)
    print("🏆 【顶刊论文全模型最终对比总表 (Grand Benchmark Comparison)】")
    print("=" * 115)
    print(df_benchmark.to_string(index=False))
    print("=" * 115 + "\n")

    if return_per_seed:
        return df_benchmark, per_seed_results
    return df_benchmark


if __name__ == "__main__":
    df_res, stats = run_10_seeds_hard_monotonic(seeds=[42])
