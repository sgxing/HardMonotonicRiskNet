import json
from collections import defaultdict
import os
# ---- ★ 可复现性 (Mac M5 / Apple Silicon + Metal 后端) ----
#os.environ['PYTHONHASHSEED'] = '0'                       # Python dict/set 遍历顺序确定
#os.environ['XLA_FLAGS'] = '--xla_gpu_autotune_level=0'   # 关闭 XLA 自动调优 (Metal 也适用)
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
from typing import Dict, List, Tuple, Optional, Union
from sklearn.preprocessing import StandardScaler

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_NPZ_PATH = os.path.join(CURRENT_DIR, "lending_club_train_val_test.npz")
DEFAULT_RAW_CSV_PATH = "/Users/mingxi/.cache/kagglehub/datasets/wordsforthewise/lending-club/versions/3/accepted_2007_to_2018q4.csv/accepted_2007_to_2018q4.csv"
DEFAULT_BUSINESS_NPZ_PATH = os.path.join(CURRENT_DIR, "business_train_val_test.npz")
DEFAULT_BUSINESS_RAW_PATH = "/Users/mingxi/Documents/业务扩展/code2/user_sample_dd_out_new/part-*.csv"

DATASET_ALIASES = {
    "lending_club": "lending_club",
    "lendingclub": "lending_club",
    "lc": "lending_club",
    "business": "business",
    "biz": "business",
    "commercial": "business",
}


def normalize_dataset_name(dataset: str) -> str:
    """将命令行/调用方传入的数据集别名规范化为 'lending_club' 或 'business'。"""
    key = (dataset or "lending_club").strip().lower()
    if key not in DATASET_ALIASES:
        raise ValueError(f"未知数据集名称: {dataset}，支持的数据集: ['lending_club', 'lc', 'business', 'biz']")
    return DATASET_ALIASES[key]

def print_mob_crosstab(name, y_mob6, y_mob3):
    """
    打印 mob6 与 mob3 标签的交叉分布 (2×2 列联表) 及业务转化率
    • 行: mob3 状态 (0: 3月内未逾期, 1: 3月内已逾期)
    • 列: mob6 状态 (0: 6月内未逾期, 1: 6月内已逾期)
    """
    n = len(y_mob6)
    y6 = np.asarray(y_mob6, dtype=np.int64)
    y3 = np.asarray(y_mob3, dtype=np.int64)

    m00 = int(((y6 == 0) & (y3 == 0)).sum())   # mob6=0, mob3=0 (始终未逾期)
    m01 = int(((y6 == 0) & (y3 == 1)).sum())   # mob6=0, mob3=1 (反转异常，业务定义上应为 0)
    m10 = int(((y6 == 1) & (y3 == 0)).sum())   # mob6=1, mob3=0 (增量逾期: 3月正常但6月逾期)
    m11 = int(((y6 == 1) & (y3 == 1)).sum())   # mob6=1, mob3=1 (早期逾期并持续至6月)

    print(f"\n{'='*22} {name} (N={n:,}) — MOB3 × MOB6 交叉分布 {'='*22}")
    header_label = "mob3 \\ mob6"
    print(f"{header_label:<16}{'mob6=0':>12}{'mob6=1':>12}{'合计':>12}")
    print("-" * 54)
    print(f"{'mob3=0 (早期正常)':<16}{m00:>12,}{m10:>12,}{m00+m10:>12,}")
    print(f"{'mob3=1 (早期逾期)':<16}{m01:>12,}{m11:>12,}{m01+m11:>12,}")
    print(f"{'合计':<16}{m00+m01:>12,}{m10+m11:>12,}{n:>12,}")

    mob6_pos = m10 + m11
    mob3_pos = m01 + m11
    p_m11_m6 = (m11 / mob6_pos * 100) if mob6_pos > 0 else 0.0
    p_m11_m3 = (m11 / mob3_pos * 100) if mob3_pos > 0 else 0.0
    p_delta  = (m10 / (m00 + m10) * 100) if (m00 + m10) > 0 else 0.0

    print(f"\n  • 增量逾期转化率 P(mob6=1 | mob3=0) : {p_delta:6.2f}%  ({m10:,}/{m00+m10:,})  [ESMM 增量塔拟合核心]")
    print(f"  • mob3 恶化维持率 P(mob6=1 | mob3=1) : {p_m11_m3:6.2f}%  ({m11:,}/{mob3_pos:,})  [单调性检验: mob3=1 导致 mob6=1]")
    print(f"  • mob6 归因来自早期逾期占比           : {p_m11_m6:6.2f}%  ({m11:,}/{mob6_pos:,})")
    if m01 > 0:
        print(f"  • ⚠️ 异常反转样本 (mob3=1 但 mob6=0) : {m01:,}  (请核查数据标签定义)")
    else:
        print(f"  • 严格单调性检验通过 (mob3=1 但 mob6=0 为 0)")

    ct_df = pd.DataFrame(
        [[m00, m10, m00 + m10], [m01, m11, m01 + m11], [m00 + m01, m10 + m11, n]],
        index=['mob3=0', 'mob3=1', '合计'],
        columns=['mob6=0', 'mob6=1', '合计']
    )
    return ct_df

def build_lending_club_high_dim_features(csv_path):
    # 1. 严格剔除贷后前瞻泄露变量（催收、核销金额、收回本息、贷后纾困与债务重组等）
    leakage_cols = [
        'collection_recovery_fee', 'recoveries', 'total_rec_prncp', 'total_rec_int',
        'total_rec_late_fee', 'total_pymnt', 'total_pymnt_inv', 'last_pymnt_amnt',
        'next_pymnt_d', 'out_prncp', 'out_prncp_inv', 'debt_settlement_flag',
        'debt_settlement_flag_date', 'settlement_status', 'settlement_date',
        'settlement_amount', 'settlement_percentage', 'settlement_term',
        'hardship_flag', 'hardship_type', 'hardship_reason', 'hardship_status',
        'deferral_term', 'hardship_amount', 'hardship_start_date', 'hardship_end_date',
        'payment_plan_start_date', 'hardship_length', 'hardship_dpd', 'hardship_loan_status',
        'orig_projected_additional_accrued_interest', 'hardship_payoff_balance_amount',
        'hardship_last_payment_amount', 'disbursement_method', 'pymnt_plan',
        'last_credit_pull_d', 'last_fico_range_low', 'last_fico_range_high', 'verification_status_joint', 'sec_app_earliest_cr_line',
        'int_rate','sub_grade','grade'
    ]
    
    # 2. 读取数据并保留已结案订单
    df = pd.read_csv(csv_path, low_memory=False)
    df['issue_dt'] = pd.to_datetime(df['issue_d'], format='%b-%Y')
    df = df[(df['issue_dt'] <= '2018-06-01') & (df['issue_dt'] >= '2016-06-01')].copy().reset_index(drop=True)
    # 3. 构造 MOB3 和 MOB6 跨期标签与时序排序字段 issue_dt
    last_pymnt_dt = pd.to_datetime(df['last_pymnt_d'], format='%b-%Y')
    pay_mths = ((last_pymnt_dt.dt.year - df['issue_dt'].dt.year) * 12 + 
                (last_pymnt_dt.dt.month - df['issue_dt'].dt.month)).fillna(0)
    
    bad_statuses = [
        'Charged Off',
        'Default',
        'Late (31-120 days)',
        'Does not meet the credit policy. Status:Charged Off'
    ]
    is_bad = df['loan_status'].isin(bad_statuses)
    df['y_mob3'] = ((is_bad) & (pay_mths <= 3)).astype(int)
    df['y_mob6'] = ((is_bad) & (pay_mths <= 6)).astype(int)
    
    # 按照 issue_dt 时间先后顺序严格升序排序
    df = df.sort_values('issue_dt').reset_index(drop=True)
    
    # 剔除日期与泄露列
    df.drop(columns=leakage_cols + ['loan_status', 'last_pymnt_d'], inplace=True, errors='ignore')
    
    # 4. 衍生核心金融压力与比率交互特征（约 20+ 维）
    earliest_dt = pd.to_datetime(df['earliest_cr_line'], format='%b-%Y')
    df['cr_history_mths'] = ((df['issue_dt'].dt.year - earliest_dt.dt.year) * 12 + 
                             (df['issue_dt'].dt.month - earliest_dt.dt.month)).fillna(0)
    
    df['fico_avg'] = (df['fico_range_low'] + df['fico_range_high']) / 2.0
    df['pti'] = df['installment'] / (df['annual_inc'] / 12.0 + 1.0)
    df['lti'] = df['loan_amnt'] / (df['annual_inc'] + 1.0)
    df['avail_revol_credit'] = np.maximum(0, df['total_rev_hi_lim'].fillna(0) - df['revol_bal'].fillna(0))
    df['delinq_density'] = df['delinq_2yrs'] / (df['open_acc'] + 1.0)
    df['inq_density'] = df['inq_last_6mths'] / (df['total_acc'] + 1.0)
    df['revol_util_ratio'] = df['revol_bal'] / (df['total_rev_hi_lim'] + 1.0)
    df['tot_cur_bal_to_inc'] = df['tot_cur_bal'] / (df['annual_inc'] + 1.0)
    
    # 7. 移除非特征字段与高基数文本 (emp_title 等)
    drop_meta = ['id', 'member_id', 'url', 'desc', 'title', 'zip_code', 'issue_d', 'earliest_cr_line', 'emp_title','policy_code']
    df.drop(columns=drop_meta, inplace=True, errors='ignore')
    
    feature_count = len([c for c in df.columns if c not in ['y_mob3', 'y_mob6', 'issue_dt']])
    feature_list = [c for c in df.columns if c not in ['y_mob3', 'y_mob6', 'issue_dt']]
    df[feature_list] = df[feature_list].fillna(-1)
    print(f"数据清洗与高维特征衍生完成！当前总特征维度: {feature_count} 维")
    return df

def compute_woe_maps(df, y, cols, smoothing=0.5, min_count=20):
    maps = {}
    iv_dict = {}
    N_total = len(df)
    total_bad = int(y.sum())
    total_good = int(N_total - total_bad)
    
    for col in cols:
        ser = df[col].fillna('__MISSING__').astype(str)
        cat_counts = ser.value_counts()
        low_cats = set(cat_counts[cat_counts < min_count].index)
        if low_cats:
            ser = ser.where(~ser.isin(low_cats), '<UNK>')
        
        df_temp = pd.DataFrame({'cat': ser, 'y': y})
        stats = df_temp.groupby('cat')['y'].agg(['sum', 'count'])
        bad = stats['sum']
        good = stats['count'] - bad
        n_cats = len(stats)
        
        bad_smooth = bad + smoothing
        good_smooth = good + smoothing
        global_bad_smooth = total_bad + smoothing * n_cats
        global_good_smooth = total_good + smoothing * n_cats
        
        p_bad = bad_smooth / global_bad_smooth
        p_good = good_smooth / global_good_smooth
        
        woe = np.log(p_bad / p_good)
        iv = np.sum((p_bad - p_good) * woe)
        
        wmap = woe.to_dict()
        if '<UNK>' not in wmap:
            wmap['<UNK>'] = 0.0
        maps[col] = wmap
        iv_dict[col] = float(iv)
    return maps, iv_dict

def get_woe_matrix(df, woe_maps, cols):
    out = pd.DataFrame(index=df.index)
    for col in cols:
        wmap = woe_maps[col]
        unk_woe = wmap.get('<UNK>', 0.0)
        ser = df[col].fillna('__MISSING__').astype(str)
        out[f'{col}_woe'] = ser.map(wmap).fillna(unk_woe).astype(np.float32)
    return out

def compute_continuous_iv_dict(df, y, cont_cols, n_bins=10, smoothing=0.5):
    """
    在训练集上严格计算连续数值特征的 IV 值 (10等频分箱，缺失值作为独立分箱 '__MISSING__')
    """
    cont_iv_dict = {}
    total_bad = int(y.sum())
    total_good = int(len(df) - total_bad)
    
    for col in cont_cols:
        ser = df[col]
        is_missing = ser.isna() | (ser == -1)
        valid_vals = ser[~is_missing]
        
        if len(valid_vals) == 0:
            cont_iv_dict[col] = 0.0
            continue
            
        try:
            bins = pd.qcut(valid_vals, q=n_bins, duplicates='drop')
            cat_ser = pd.Series(index=ser.index, dtype='object')
            cat_ser[~is_missing] = bins.astype(str)
        except Exception:
            bins = pd.cut(valid_vals, bins=n_bins, duplicates='drop')
            cat_ser = pd.Series(index=ser.index, dtype='object')
            cat_ser[~is_missing] = bins.astype(str)
            
        if is_missing.any():
            cat_ser[is_missing] = '__MISSING__'
            
        df_temp = pd.DataFrame({'bin': cat_ser, 'y': y})
        stats = df_temp.groupby('bin', observed=True)['y'].agg(['sum', 'count'])
        bad = stats['sum']
        good = stats['count'] - bad
        n_cats = len(stats)
        
        p_bad = (bad + smoothing) / (total_bad + smoothing * n_cats)
        p_good = (good + smoothing) / (total_good + smoothing * n_cats)
        
        woe = np.log(p_bad / p_good)
        iv = float(np.sum((p_bad - p_good) * woe))
        cont_iv_dict[col] = iv
        
    return cont_iv_dict

def get_iv_level(iv):
    if iv >= 0.5:
        return "极高区分度 (IV >= 0.5)"
    elif iv >= 0.3:
        return "强预测能力 (0.3 <= IV < 0.5)"
    elif iv >= 0.1:
        return "中等预测能力 (0.1 <= IV < 0.3)"
    elif iv >= 0.02:
        return "较弱预测能力 (0.02 <= IV < 0.1)"
    else:
        return "微弱/无显著贡献 (IV < 0.02)"

def process_lending_club_dataset(
    csv_path: str = DEFAULT_RAW_CSV_PATH,
    npz_save_path: Optional[str] = DEFAULT_NPZ_PATH
) -> Dict[str, Union[np.ndarray, list]]:
    """
    执行 Lending Club 全量特征工程流水线并返回训练集、验证集、测试集。
    若指定 npz_save_path，则自动将处理结果持久化为高速压缩 NPZ 文件。
    """
    print(f"📖 正在从 CSV 读取数据: {csv_path}")
    df_featured = build_lending_club_high_dim_features(csv_path)

    # 按照 issue_dt 时间先后顺序，按照 0.70 : 0.15 : 0.15 切分为训练集、验证集、测试集
    N = len(df_featured)
    n_train = int(N * 0.70)
    n_valid = int(N * 0.15)

    df_train = df_featured.iloc[:n_train].copy().reset_index(drop=True)
    df_valid = df_featured.iloc[n_train:n_train + n_valid].copy().reset_index(drop=True)
    df_test = df_featured.iloc[n_train + n_valid:].copy().reset_index(drop=True)

    print("\n" + "="*25 + " 时序切分完成 (0.70 : 0.15 : 0.15) " + "="*25)
    print(f"总样本数: {N:,} 行")
    print(f"训练集 (Train) : {len(df_train):,} 行 ({len(df_train)/N*100:.1f}%) | 时间跨度: {df_train['issue_dt'].min().strftime('%Y-%m')} 至 {df_train['issue_dt'].max().strftime('%Y-%m')} | MOB3违约率: {df_train['y_mob3'].mean():.4f} | MOB6违约率: {df_train['y_mob6'].mean():.4f}")
    print(f"验证集 (Valid) : {len(df_valid):,} 行 ({len(df_valid)/N*100:.1f}%) | 时间跨度: {df_valid['issue_dt'].min().strftime('%Y-%m')} 至 {df_valid['issue_dt'].max().strftime('%Y-%m')} | MOB3违约率: {df_valid['y_mob3'].mean():.4f} | MOB6违约率: {df_valid['y_mob6'].mean():.4f}")
    print(f"测试集 (Test)  : {len(df_test):,} 行 ({len(df_test)/N*100:.1f}%) | 时间跨度: {df_test['issue_dt'].min().strftime('%Y-%m')} 至 {df_test['issue_dt'].max().strftime('%Y-%m')} | MOB3违约率: {df_test['y_mob3'].mean():.4f} | MOB6违约率: {df_test['y_mob6'].mean():.4f}")
    print("=" * 75)

    # 调用交叉列联表打印三集单调性与违约分布
    print_mob_crosstab("训练集 (Train)", df_train['y_mob6'], df_train['y_mob3'])
    print_mob_crosstab("验证集 (Valid)", df_valid['y_mob6'], df_valid['y_mob3'])
    print_mob_crosstab("测试集 (Test/OOT)", df_test['y_mob6'], df_test['y_mob3'])

    # ── 6.1 安全过滤：剔除高基数非结构化文本 (emp_title) 及贷后前瞻列 ──
    unwanted_cols = [
        'policy_code', 'emp_title', 'zip_code', 'title', 'desc', 'issue_d', 'earliest_cr_line',
        'debt_settlement_flag_date', 'settlement_status', 'settlement_date',
        'settlement_amount', 'settlement_percentage', 'settlement_term',
        'hardship_flag', 'hardship_type', 'hardship_reason', 'hardship_status',
        'deferral_term', 'hardship_amount', 'hardship_start_date', 'hardship_end_date',
        'payment_plan_start_date', 'hardship_length', 'hardship_dpd', 'hardship_loan_status',
        'orig_projected_additional_accrued_interest', 'hardship_payoff_balance_amount',
        'hardship_last_payment_amount', 'disbursement_method', 'pymnt_plan', 'last_credit_pull_d', 'last_fico_range_low', 'last_fico_range_high',
        'term','application_type','initial_list_status'
    ]
    drop_existing = [c for c in unwanted_cols if c in df_train.columns]
    if drop_existing:
        print(f"已过滤高基数文本与贷后前瞻列 ({len(drop_existing)} 个): {drop_existing}")
        df_train.drop(columns=drop_existing, inplace=True, errors='ignore')
        df_valid.drop(columns=drop_existing, inplace=True, errors='ignore')
        df_test.drop(columns=drop_existing, inplace=True, errors='ignore')

    # ── 6.2 零方差常数列自动过滤 ──
    candidate_features = [c for c in df_train.columns if c not in ['issue_dt', 'y_mob3', 'y_mob6']]
    zero_var_cols = [c for c in candidate_features if df_train[c].nunique(dropna=True) <= 1]
    if zero_var_cols:
        print(f"已自动过滤零方差常数列 ({len(zero_var_cols)} 个): {zero_var_cols}")
        df_train.drop(columns=zero_var_cols, inplace=True, errors='ignore')
        df_valid.drop(columns=zero_var_cols, inplace=True, errors='ignore')
        df_test.drop(columns=zero_var_cols, inplace=True, errors='ignore')

    # ── 6.4 特征三分类精准分流 ──
    current_features = [c for c in df_train.columns if c not in ['issue_dt', 'y_mob3', 'y_mob6']]
    cat_cols = ['grade', 'sub_grade', 'emp_length', 'home_ownership', 'verification_status', 'purpose', 'addr_state']
    cat_cols = [c for c in cat_cols if c in current_features]
    continuous_cols = [c for c in current_features if c not in cat_cols]

    print(f"\n特征精准分流:")
    print(f"  • 多分类变量 (计算缺失独立分箱 WOE)   : {len(cat_cols)} 维 -> {cat_cols}")
    print(f"  • 连续数值特征 (进行 Z-score 标准化)    : {len(continuous_cols)} 维")

    # ── 6.5 第一路：多分类变量 WOE 计算 ──
    print("\n正在计算多分类变量 WOE (缺失值作为独立分箱)...")
    woe_maps, iv_dict = compute_woe_maps(df_train, df_train['y_mob6'], cat_cols, smoothing=0.5, min_count=20)
    X_train_woe = get_woe_matrix(df_train, woe_maps, cat_cols)
    X_valid_woe = get_woe_matrix(df_valid, woe_maps, cat_cols)
    X_test_woe  = get_woe_matrix(df_test,  woe_maps, cat_cols)

    # ── 6.7 第二路：连续数值特征严格标准化 (StandardScaler，基于训练集拟合) ──
    df_train_cont_imp = df_train[continuous_cols]
    df_valid_cont_imp = df_valid[continuous_cols]
    df_test_cont_imp  = df_test[continuous_cols]

    scaler = StandardScaler()
    scaler.fit(df_train_cont_imp)

    X_train_cont_scaled = pd.DataFrame(scaler.transform(df_train_cont_imp), columns=continuous_cols, index=df_train.index).astype(np.float32)
    X_valid_cont_scaled = pd.DataFrame(scaler.transform(df_valid_cont_imp), columns=continuous_cols, index=df_valid.index).astype(np.float32)
    X_test_cont_scaled  = pd.DataFrame(scaler.transform(df_test_cont_imp),  columns=continuous_cols, index=df_test.index).astype(np.float32)

    # ── 6.8 最终特征横向拼接 (Continuous Scaled + WOE) ──
    X_train = pd.concat([X_train_cont_scaled, X_train_woe], axis=1)
    X_valid = pd.concat([X_valid_cont_scaled, X_valid_woe], axis=1)
    X_test  = pd.concat([X_test_cont_scaled,  X_test_woe],  axis=1)

    final_feature_names = X_train.columns.tolist()

    y_train_mob3 = df_train['y_mob3'].values.astype(np.int64)
    y_train_mob6 = df_train['y_mob6'].values.astype(np.int64)
    y_valid_mob3 = df_valid['y_mob3'].values.astype(np.int64)
    y_valid_mob6 = df_valid['y_mob6'].values.astype(np.int64)
    y_test_mob3  = df_test['y_mob3'].values.astype(np.int64)
    y_test_mob6  = df_test['y_mob6'].values.astype(np.int64)

    # ── 6.9 数据集质量与规格验证报告 ──
    print("\n" + "=" * 75)
    print("🚀 最终建模数据集构建完成！特征结构校验通过:")
    print("=" * 75)
    print(f"X_train 维度: {X_train.shape} | 缺失值数: {X_train.isna().sum().sum()}")
    print(f"X_valid 维度: {X_valid.shape} | 缺失值数: {X_valid.isna().sum().sum()}")
    print(f"X_test  维度: {X_test.shape}  | 缺失值数: {X_test.isna().sum().sum()}")
    print("-" * 75)
    print(f"y_train: MOB3 逾期数={y_train_mob3.sum():,} ({y_train_mob3.mean():.4f}), MOB6 逾期数={y_train_mob6.sum():,} ({y_train_mob6.mean():.4f})")
    print(f"y_valid: MOB3 逾期数={y_valid_mob3.sum():,} ({y_valid_mob3.mean():.4f}), MOB6 逾期数={y_valid_mob6.sum():,} ({y_valid_mob6.mean():.4f})")
    print(f"y_test : MOB3 逾期数={y_test_mob3.sum():,} ({y_test_mob3.mean():.4f}), MOB6 逾期数={y_test_mob6.sum():,} ({y_test_mob6.mean():.4f})")
    print("=" * 75)

    # ── 6.10 计算并打印信息价值 (IV) ──
    print("\n正在计算连续变量信息价值 (IV)...")
    cont_iv_dict = compute_continuous_iv_dict(df_train, df_train['y_mob6'], continuous_cols, n_bins=10)

    # 打印连续变量 Top 20 IV 榜
    print("\n" + "=" * 75)
    print("📈 连续数值特征信息价值 (Top 20, 基准: MOB6):")
    sorted_cont_iv = sorted(cont_iv_dict.items(), key=lambda x: x[1], reverse=True)
    for col, iv in sorted_cont_iv[:20]:
        print(f"  {col:<26}{iv:<12.4f}{get_iv_level(iv)}")
    print("=" * 75)

    # ── 转为标准 float32 NumPy ndarray ──
    X_train_arr = np.asarray(X_train.values, dtype=np.float32)
    X_valid_arr = np.asarray(X_valid.values, dtype=np.float32)
    X_test_arr  = np.asarray(X_test.values,  dtype=np.float32)

    # ── 6.11 持久化导出为高速 NPZ 格式 ──
    if npz_save_path:
        np.savez_compressed(
            npz_save_path,
            X_train=X_train_arr, y_train_mob3=y_train_mob3, y_train_mob6=y_train_mob6,
            X_valid=X_valid_arr, y_valid_mob3=y_valid_mob3, y_valid_mob6=y_valid_mob6,
            X_test=X_test_arr,   y_test_mob3=y_test_mob3,   y_test_mob6=y_test_mob6,
            feature_names=np.array(final_feature_names)
        )
        print(f"✅ 数据集已成功持久化保存至: {npz_save_path}")

    return {
        "X_train": X_train_arr,
        "y_train_mob3": y_train_mob3,
        "y_train_mob6": y_train_mob6,
        "X_valid": X_valid_arr,
        "y_valid_mob3": y_valid_mob3,
        "y_valid_mob6": y_valid_mob6,
        "X_test": X_test_arr,
        "y_test_mob3": y_test_mob3,
        "y_test_mob6": y_test_mob6,
        "feature_names": final_feature_names,
    }

# ====================================================================
# 商业信贷数据集 (Business Dataset) 处理流水线 (整合自 read_business_data.ipynb)
# ====================================================================

BUSINESS_NUMERIC_COLS = [
    "age",
    "phone_number_num",
    "phone_update_diff",
    "phone_update_last_zj",
    "phone_update_first_zj",
    "live_province_num",
    "live_city_num",
    "line_address_num",
    "live_update_last_zj",
    "live_update_first_zj",
    "job_cmpy_num",
    "job_update_last_zj",
    "job_update_first_zj",
    "job_cmpy_avg_dur",
    "gjj_amt",
]

BUSINESS_STRING_COLS = [
    "gender",
    "education",
    "province",
    "city",
    "district",
    "marital_status",
]

PRODUCT_TO_INST_CATEGORY = {
    "商业银行": "bank",
    "消费金融公司": "consumer_fin",
    "小额贷款公司": "micro_loan",
    "融资担保公司": "guarantee",
}
INST_CATEGORIES = ["bank", "consumer_fin", "micro_loan", "guarantee"]

PRODUCT_TO_PROD_CATEGORY = {
    "贷记卡": "credit_card",
    "其他个人消费贷款": "other_consumer",
    "个人住房商业贷款": "housing_commercial",
}
PROD_CATEGORIES = ["credit_card", "other_consumer", "housing_commercial"]

QUERY_ORG_TYPES = PRODUCT_TO_INST_CATEGORY
N_QUERY_ORG = len(QUERY_ORG_TYPES)
QUERY_FEAT_DIM = 13 + N_QUERY_ORG * 11  # 57 维


def _parse_json_seq(json_str):
    if not isinstance(json_str, str) or json_str == "[]" or json_str == "":
        return []
    try:
        return json.loads(json_str)
    except (json.JSONDecodeError, TypeError):
        return []


def _parse_report_time(val: str) -> datetime:
    """解析 report_time → datetime (往前推 6 个月作为实际特征截止时间)"""
    dt = datetime.fromisoformat(val)
    dt = dt.replace(day=1)
    m = dt.month - 6
    y = dt.year
    if m <= 0:
        m += 12
        y -= 1
    return dt.replace(year=y, month=m)


def _parse_sequences_and_labels(df: pd.DataFrame):
    """从商业数据集 DataFrame 提取序列、报告时间及双目标标签"""
    loan_seqs = df["loan_seq_before_6m_list"].apply(_parse_json_seq).tolist()
    query_seqs = df["query_req_before_6m_list"].apply(_parse_json_seq).tolist()
    report_times = df["report_time"].apply(_parse_report_time).tolist()

    y_mob6 = df["loan_5y_after_6m_overdue_list"].apply(
        lambda x: 0 if (not isinstance(x, str) or x == "[]") else 1
    ).values.astype(np.int64)
    y_mob3 = df["loan_5y_after_3m_overdue_list"].apply(
        lambda x: 0 if (not isinstance(x, str) or x == "[]") else 1
    ).values.astype(np.int64)
    return loan_seqs, query_seqs, report_times, y_mob6, y_mob3


def _build_category_ratio_feats(
    categories: List[str],
    cat_amt: Dict[str, float],
    cat_cnt: Dict[str, int],
    cat_amt_1m: Dict[str, float],
    cat_cnt_1m: Dict[str, int],
    cat_amt_3m: Dict[str, float],
    cat_cnt_3m: Dict[str, int],
    cat_amt_6m: Dict[str, float],
    cat_cnt_6m: Dict[str, int],
    cat_amt_12m: Dict[str, float],
    cat_cnt_12m: Dict[str, int],
    total_amt: float,
    n_loans: int,
    recent_1: int,
    recent_3: int,
    recent_6: int,
    recent_12: int,
    recent_amt_1m: float,
    recent_amt_3m: float,
    recent_amt_6m: float,
    recent_amt_12m: float,
) -> List[float]:
    feats: List[float] = []
    for cat in categories:
        amt_r = cat_amt[cat] / total_amt if total_amt > 0 else 0.0
        cnt_r = cat_cnt[cat] / n_loans if n_loans > 0 else 0.0
        a12, c12 = cat_amt_12m[cat], cat_cnt_12m[cat]
        a6, c6 = cat_amt_6m[cat], cat_cnt_6m[cat]
        a3, c3 = cat_amt_3m[cat], cat_cnt_3m[cat]
        a1, c1 = cat_amt_1m[cat], cat_cnt_1m[cat]

        feats.extend([
            amt_r,
            cnt_r,
            a12 / recent_amt_12m if recent_amt_12m > 0 else 0.0,
            c12 / recent_12 if recent_12 > 0 else 0.0,
            a6 / recent_amt_6m if recent_amt_6m > 0 else 0.0,
            c6 / recent_6 if recent_6 > 0 else 0.0,
            a3 / recent_amt_3m if recent_amt_3m > 0 else 0.0,
            c3 / recent_3 if recent_3 > 0 else 0.0,
            a1 / recent_amt_1m if recent_amt_1m > 0 else 0.0,
            c1 / recent_1 if recent_1 > 0 else 0.0,
            a3 / a12 if a12 > 0 else 0.0,
            c3 / c12 if c12 > 0 else 0.0,
            a1 / a3 if a3 > 0 else 0.0,
            c1 / c3 if c3 > 0 else 0.0,
            a3 / a6 if a6 > 0 else 0.0,
            c3 / c6 if c6 > 0 else 0.0,
        ])
    return feats


def extract_loan_agg_features(loan_seqs, report_times) -> np.ndarray:
    """从贷款序列提取聚合特征 (137 维 = 25 基础 + 64 机构类别 + 48 产品类别)"""
    empty_dim = 25 + len(INST_CATEGORIES) * 16 + len(PROD_CATEGORIES) * 16
    feats = []
    for seq, report_dt in zip(loan_seqs, report_times):
        report_ym = report_dt.year * 12 + report_dt.month
        if not seq:
            feats.append([0] * empty_dim)
            continue

        n_loans = len(seq)
        months, prods = set(), set()
        amts, recencies = [], []
        recent_1 = recent_3 = recent_6 = recent_12 = 0
        recent_amt_1m = recent_amt_3m = recent_amt_6m = recent_amt_12m = 0.0

        inst_amt = defaultdict(float)
        inst_cnt = defaultdict(int)
        inst_amt_1m, inst_cnt_1m = defaultdict(float), defaultdict(int)
        inst_amt_3m, inst_cnt_3m = defaultdict(float), defaultdict(int)
        inst_amt_6m, inst_cnt_6m = defaultdict(float), defaultdict(int)
        inst_amt_12m, inst_cnt_12m = defaultdict(float), defaultdict(int)

        prod_amt = defaultdict(float)
        prod_cnt = defaultdict(int)
        prod_amt_1m, prod_cnt_1m = defaultdict(float), defaultdict(int)
        prod_amt_3m, prod_cnt_3m = defaultdict(float), defaultdict(int)
        prod_amt_6m, prod_cnt_6m = defaultdict(float), defaultdict(int)
        prod_amt_12m, prod_cnt_12m = defaultdict(float), defaultdict(int)

        for date_str, loan_type, amt in seq:
            year = int(date_str[:4])
            month = int(date_str[5:7])
            recency = report_ym - (year * 12 + month)
            months.add((year, month))
            prods.add(loan_type)
            amt_val = float(amt)
            amts.append(amt_val)
            recencies.append(recency)

            icat = PRODUCT_TO_INST_CATEGORY.get(loan_type.split("_")[0], "other")
            inst_amt[icat] += amt_val
            inst_cnt[icat] += 1

            pcat = PRODUCT_TO_PROD_CATEGORY.get(loan_type.split("_")[2], "other")
            prod_amt[pcat] += amt_val
            prod_cnt[pcat] += 1

            if recency <= 1:
                recent_1 += 1
                recent_amt_1m += amt_val
                inst_amt_1m[icat] += amt_val
                inst_cnt_1m[icat] += 1
                prod_amt_1m[pcat] += amt_val
                prod_cnt_1m[pcat] += 1
            if recency <= 3:
                recent_3 += 1
                recent_amt_3m += amt_val
                inst_amt_3m[icat] += amt_val
                inst_cnt_3m[icat] += 1
                prod_amt_3m[pcat] += amt_val
                prod_cnt_3m[pcat] += 1
            if recency <= 6:
                recent_6 += 1
                recent_amt_6m += amt_val
                inst_amt_6m[icat] += amt_val
                inst_cnt_6m[icat] += 1
                prod_amt_6m[pcat] += amt_val
                prod_cnt_6m[pcat] += 1
            if recency <= 12:
                recent_12 += 1
                recent_amt_12m += amt_val
                inst_amt_12m[icat] += amt_val
                inst_cnt_12m[icat] += 1
                prod_amt_12m[pcat] += amt_val
                prod_cnt_12m[pcat] += 1

        n_months = len(months)
        n_prods = len(prods)
        avg_amt = np.mean(amts)
        max_amt = np.max(amts)
        total_amt = np.sum(amts)
        avg_recency = np.mean(recencies)
        first_recency = np.max(recencies)
        last_recency = np.min(recencies)

        inst_feats = _build_category_ratio_feats(
            INST_CATEGORIES, inst_amt, inst_cnt,
            inst_amt_1m, inst_cnt_1m, inst_amt_3m, inst_cnt_3m,
            inst_amt_6m, inst_cnt_6m, inst_amt_12m, inst_cnt_12m,
            total_amt, n_loans, recent_1, recent_3, recent_6, recent_12,
            recent_amt_1m, recent_amt_3m, recent_amt_6m, recent_amt_12m,
        )
        prod_feats = _build_category_ratio_feats(
            PROD_CATEGORIES, prod_amt, prod_cnt,
            prod_amt_1m, prod_cnt_1m, prod_amt_3m, prod_cnt_3m,
            prod_amt_6m, prod_cnt_6m, prod_amt_12m, prod_cnt_12m,
            total_amt, n_loans, recent_1, recent_3, recent_6, recent_12,
            recent_amt_1m, recent_amt_3m, recent_amt_6m, recent_amt_12m,
        )

        feats.append([
            n_loans, n_months, n_prods, avg_amt, max_amt, total_amt,
            avg_recency, first_recency, last_recency,
            recent_1, recent_3, recent_6, recent_12,
            recent_amt_1m, recent_amt_3m, recent_amt_6m, recent_amt_12m,
            (recent_1 / recent_3) if recent_3 != 0 else 0.0,
            (recent_3 / recent_6) if recent_6 != 0 else 0.0,
            (recent_3 / recent_12) if recent_12 != 0 else 0.0,
            (recent_amt_1m / recent_amt_3m) if recent_amt_3m != 0 else 0.0,
            (recent_amt_3m / recent_amt_6m) if recent_amt_6m != 0 else 0.0,
            (recent_amt_3m / recent_amt_12m) if recent_amt_12m != 0 else 0.0,
            n_prods / max(n_loans, 1),
            n_loans / max(n_months, 1),
        ] + inst_feats + prod_feats)
    return np.array(feats, dtype=np.float32)


def extract_query_agg_features(query_seqs, report_times) -> np.ndarray:
    """从查询序列提取聚合特征 (57 维 = 13 基础 + 4 机构 × 11 时间维度)"""
    feats = []
    for seq, report_dt in zip(query_seqs, report_times):
        report_ym = report_dt.year * 12 + report_dt.month
        if not seq:
            feats.append([0] * QUERY_FEAT_DIM)
            continue

        n_queries = len(seq)
        orgs, reasons = set(), set()
        recencies = []
        recent_1 = recent_3 = recent_6 = recent_12 = 0
        org_cnt_1m = defaultdict(int)
        org_cnt_3m = defaultdict(int)
        org_cnt_6m = defaultdict(int)
        org_cnt_12m = defaultdict(int)

        for date_str, org_type, reason in seq:
            year = int(date_str[:4])
            month = int(date_str[5:7])
            recency = report_ym - (year * 12 + month)
            orgs.add(org_type)
            reasons.add(reason)
            recencies.append(recency)
            if recency <= 1:
                recent_1 += 1
                org_cnt_1m[org_type] += 1
            if recency <= 3:
                recent_3 += 1
                org_cnt_3m[org_type] += 1
            if recency <= 6:
                recent_6 += 1
                org_cnt_6m[org_type] += 1
            if recency <= 12:
                recent_12 += 1
                org_cnt_12m[org_type] += 1

        n_orgs = len(orgs)
        org_feats = []
        for ot in QUERY_ORG_TYPES:
            c1 = org_cnt_1m[ot]
            c3 = org_cnt_3m[ot]
            c6 = org_cnt_6m[ot]
            c12 = org_cnt_12m[ot]
            org_feats.extend([
                c1, c3, c6, c12,
                c1 / recent_1 if recent_1 > 0 else 0.0,
                c3 / recent_3 if recent_3 > 0 else 0.0,
                c6 / recent_6 if recent_6 > 0 else 0.0,
                c12 / recent_12 if recent_12 > 0 else 0.0,
                c1 / c3 if c3 > 0 else 0.0,
                c3 / c6 if c6 > 0 else 0.0,
                c3 / c12 if c12 > 0 else 0.0,
            ])

        feats.append([
            n_queries,
            n_orgs,
            len(reasons),
            np.mean(recencies),
            np.max(recencies),
            np.min(recencies),
            recent_3,
            recent_6,
            recent_12,
            n_queries / max(n_orgs, 1),
            (recent_1 / recent_3) if recent_3 != 0 else 0.0,
            (recent_3 / recent_6) if recent_6 != 0 else 0.0,
            (recent_3 / recent_12) if recent_12 != 0 else 0.0,
        ] + org_feats)
    return np.array(feats, dtype=np.float32)


def compute_business_woe_maps(df: pd.DataFrame, y: np.ndarray, cols: List[str], smoothing: float = 0.5, min_count: int = 100):
    """在商业数据集训练集上计算 WOE 映射 (district 保留 Top 200，低频类别合并至 <UNK>)"""
    N_total = len(df)
    total_bad = y.sum()
    total_good = N_total - total_bad
    maps = {}

    for col in cols:
        ser = df[col].fillna("__MISSING__").astype(str)
        if col == "district":
            top200 = ser.value_counts().head(200).index.tolist()
            ser = ser.where(ser.isin(top200), "<UNK>")

        cat_counts = ser.value_counts()
        low_freq_cats = set(cat_counts[cat_counts < min_count].index)
        low_freq_cats.discard("<UNK>")
        if low_freq_cats:
            ser = ser.where(~ser.isin(low_freq_cats), "<UNK>")

        df_temp = pd.DataFrame({"cat": ser, "y": y})
        stats = df_temp.groupby("cat")["y"].agg(["sum", "count"])
        n_cats = len(stats)
        bad_smooth = stats["sum"] + smoothing
        good_smooth = stats["count"] - stats["sum"] + smoothing
        global_bad_smooth = total_bad + smoothing * n_cats
        global_good_smooth = total_good + smoothing * n_cats
        woe = np.log((bad_smooth / global_bad_smooth) / (good_smooth / global_good_smooth))
        maps[col] = woe.to_dict()
    return maps


def transform_business_woe(df: pd.DataFrame, woe_maps: Dict[str, Dict[str, float]], cols: List[str]) -> np.ndarray:
    """将商业数据集 WOE 映射应用到 DataFrame，未知类别回退至 <UNK>"""
    parts = []
    for col in cols:
        ser = df[col].fillna("__MISSING__").astype(str)
        wmap = woe_maps[col]
        if col == "district":
            ser = ser.where(ser.isin(wmap), "<UNK>")
        unk_woe = wmap.get("<UNK>", 0.0)
        parts.append(ser.map(wmap).fillna(unk_woe).values)
    return np.column_stack(parts).astype(np.float32)


def _build_business_feature_names(numeric_cols: List[str], string_cols: List[str]) -> List[str]:
    names = list(numeric_cols) + [
        "loan_n_loans", "loan_n_months", "loan_n_prods", "loan_avg_amt", "loan_max_amt", "loan_total_amt",
        "loan_avg_recency", "loan_first_recency", "loan_last_recency",
        "loan_recent_1m", "loan_recent_3m", "loan_recent_6m", "loan_recent_12m",
        "loan_recent_amt_1m", "loan_recent_amt_3m", "loan_recent_amt_6m", "loan_recent_amt_12m",
        "loan_recent_1_3_rate", "loan_recent_3_6_rate", "loan_recent_3_12_rate",
        "loan_recent_amt_1_3_rate", "loan_recent_amt_3_6_rate", "loan_recent_amt_3_12_rate",
        "loan_prod_diversity", "loan_loans_per_month",
    ]
    cat_suffixes = [
        "amt_ratio", "cnt_ratio", "amt_12m_ratio", "cnt_12m_ratio",
        "amt_6m_ratio", "cnt_6m_ratio", "amt_3m_ratio", "cnt_3m_ratio",
        "amt_1m_ratio", "cnt_1m_ratio", "recent_3m_12m_amt", "recent_3m_12m_cnt",
        "recent_1m_3m_amt", "recent_1m_3m_cnt", "recent_3m_6m_amt", "recent_3m_6m_cnt",
    ]
    for cat in INST_CATEGORIES + PROD_CATEGORIES:
        names.extend([f"loan_{cat}_{sfx}" for sfx in cat_suffixes])

    names.extend([
        "query_n_queries", "query_n_orgs", "query_n_reasons",
        "query_avg_recency", "query_first_recency", "query_last_recency",
        "query_recent_3m", "query_recent_6m", "query_recent_12m",
        "query_queries_per_org", "query_recent_1_3_rate", "query_recent_3_6_rate", "query_recent_3_12_rate",
    ])
    for ot_name in QUERY_ORG_TYPES:
        ot = PRODUCT_TO_INST_CATEGORY[ot_name]
        names.extend([
            f"query_{ot}_cnt_1m", f"query_{ot}_cnt_3m", f"query_{ot}_cnt_6m", f"query_{ot}_cnt_12m",
            f"query_{ot}_cnt_1m_ratio", f"query_{ot}_cnt_3m_ratio", f"query_{ot}_cnt_6m_ratio", f"query_{ot}_cnt_12m_ratio",
            f"query_{ot}_recent_1m_3m_cnt", f"query_{ot}_recent_3m_6m_cnt", f"query_{ot}_recent_3m_12m_cnt",
        ])
    names.extend([f"{col}_woe" for col in string_cols])
    return names


def process_business_dataset(
    raw_path: str = DEFAULT_BUSINESS_RAW_PATH,
    npz_save_path: Optional[str] = DEFAULT_BUSINESS_NPZ_PATH,
) -> Dict[str, Union[np.ndarray, list]]:
    """
    执行商业信贷数据集全量特征工程流水线 (严格对齐 read_business_data.ipynb):
    1. 读取分片 TSV/CSV (part-*.csv) 并按 report_time 严格时间外切分 Train / Valid / Test。
    2. 提取 15 维基础数值 + 137 维贷款序列聚合 + 57 维查询序列聚合 + 6 维类别 WOE (共 215 维)。
    3. 持久化保存为高速 NPZ 缓存。
    """
    if os.path.isdir(raw_path):
        file_pattern = os.path.join(raw_path, "part-*.csv")
        files = sorted(glob.glob(file_pattern)) or sorted(glob.glob(os.path.join(raw_path, "*.csv")))
    elif any(ch in raw_path for ch in "*?[]"):
        files = sorted(glob.glob(raw_path))
    else:
        files = [raw_path] if os.path.exists(raw_path) else []

    if not files:
        raise FileNotFoundError(f"未找到商业数据集原始文件: {raw_path}")

    print(f"📖 正在读取商业数据集 ({len(files)} 个分片): {raw_path}")
    df = pd.concat((pd.read_csv(f, sep="\t", escapechar="\\") for f in files), ignore_index=True)
    df_new = df[df["report_time"].notna()]
    print(f"有效 report_time 样本总量: {len(df_new):,} 行 (时间跨度: {min(df_new['report_time'])} ~ {max(df_new['report_time'])})")

    # 严格时序切分 (完全对齐 read_business_data.ipynb)
    df_test = df_new[df_new["report_time"] >= "2025-12-01 00:00:00"]
    df_train_valid = df_new[df_new["report_time"] < "2025-12-01 00:00:00"]
    df_train = df_train_valid[df_train_valid["report_time"] < "2025-09-15 00:00:00"]
    df_valid = df_train_valid[df_train_valid["report_time"] >= "2025-09-15 00:00:00"]

    print(f"时序切分完成: Train={len(df_train):,}, Valid={len(df_valid):,}, Test={len(df_test):,}")

    numeric_cols = [c for c in BUSINESS_NUMERIC_COLS if c in df_train.columns]
    string_cols = [c for c in BUSINESS_STRING_COLS if c in df_train.columns]

    print("正在解析序列特征与目标标签...")
    train_loan_seqs, train_query_seqs, train_times, y_train_mob6, y_train_mob3 = _parse_sequences_and_labels(df_train)
    valid_loan_seqs, valid_query_seqs, valid_times, y_valid_mob6, y_valid_mob3 = _parse_sequences_and_labels(df_valid)
    test_loan_seqs, test_query_seqs, test_times, y_test_mob6, y_test_mob3 = _parse_sequences_and_labels(df_test)

    X_train_num = df_train[numeric_cols].fillna(-1).astype(np.float32).values
    X_valid_num = df_valid[numeric_cols].fillna(-1).astype(np.float32).values
    X_test_num = df_test[numeric_cols].fillna(-1).astype(np.float32).values

    print("正在提取贷款聚合特征 (137 维)...")
    loan_agg_train = extract_loan_agg_features(train_loan_seqs, train_times)
    loan_agg_valid = extract_loan_agg_features(valid_loan_seqs, valid_times)
    loan_agg_test = extract_loan_agg_features(test_loan_seqs, test_times)

    print("正在提取查询聚合特征 (57 维)...")
    query_agg_train = extract_query_agg_features(train_query_seqs, train_times)
    query_agg_valid = extract_query_agg_features(valid_query_seqs, valid_times)
    query_agg_test = extract_query_agg_features(test_query_seqs, test_times)

    print("正在计算与转换 WOE 类别特征...")
    woe_maps = compute_business_woe_maps(df_train, y_train_mob6, string_cols)
    X_train_woe = transform_business_woe(df_train, woe_maps, string_cols)
    X_valid_woe = transform_business_woe(df_valid, woe_maps, string_cols)
    X_test_woe = transform_business_woe(df_test, woe_maps, string_cols)

    num_scaler = StandardScaler()
    X_train_num_s = num_scaler.fit_transform(X_train_num)
    X_valid_num_s = num_scaler.transform(X_valid_num)
    X_test_num_s = num_scaler.transform(X_test_num)

    query_agg_scaler = StandardScaler()
    query_agg_train_s = query_agg_scaler.fit_transform(query_agg_train)
    query_agg_valid_s = query_agg_scaler.transform(query_agg_valid)
    query_agg_test_s = query_agg_scaler.transform(query_agg_test)

    loan_agg_scaler = StandardScaler()
    loan_agg_train_s = loan_agg_scaler.fit_transform(loan_agg_train)
    loan_agg_valid_s = loan_agg_scaler.transform(loan_agg_valid)
    loan_agg_test_s = loan_agg_scaler.transform(loan_agg_test)

    X_train_arr = np.concatenate([X_train_num_s, loan_agg_train_s, query_agg_train_s, X_train_woe], axis=1).astype(np.float32)
    X_valid_arr = np.concatenate([X_valid_num_s, loan_agg_valid_s, query_agg_valid_s, X_valid_woe], axis=1).astype(np.float32)
    X_test_arr = np.concatenate([X_test_num_s, loan_agg_test_s, query_agg_test_s, X_test_woe], axis=1).astype(np.float32)

    final_feature_names = _build_business_feature_names(numeric_cols, string_cols)

    print("\n===== 商业数据集预处理完成，三集数据概览 =====")
    print(f"X_train_static: {X_train_arr.shape}  ({len(numeric_cols)} 基础 + {loan_agg_train.shape[1]} 贷款聚合 + {query_agg_train.shape[1]} 查询聚合 + {len(string_cols)} WOE = {X_train_arr.shape[1]})")
    print(f"X_valid_static: {X_valid_arr.shape}")
    print(f"X_test_static:  {X_test_arr.shape}")
    print(f"训练集: {len(y_train_mob6):,} 样本  MOB6正样本: {y_train_mob6.sum():,} ({y_train_mob6.mean()*100:.2f}%)  MOB3正样本: {y_train_mob3.sum():,} ({y_train_mob3.mean()*100:.2f}%)")
    print(f"验证集: {len(y_valid_mob6):,} 样本  MOB6正样本: {y_valid_mob6.sum():,} ({y_valid_mob6.mean()*100:.2f}%)  MOB3正样本: {y_valid_mob3.sum():,} ({y_valid_mob3.mean()*100:.2f}%)")
    print(f"测试集: {len(y_test_mob6):,} 样本  MOB6正样本: {y_test_mob6.sum():,} ({y_test_mob6.mean()*100:.2f}%)  MOB3正样本: {y_test_mob3.sum():,} ({y_test_mob3.mean()*100:.2f}%)")

    print_mob_crosstab("训练集 (Business Train)", y_train_mob6, y_train_mob3)
    print_mob_crosstab("验证集 (Business Valid)", y_valid_mob6, y_valid_mob3)
    print_mob_crosstab("测试集 (Business Test)", y_test_mob6, y_test_mob3)

    if npz_save_path:
        np.savez_compressed(
            npz_save_path,
            X_train=X_train_arr, y_train_mob3=y_train_mob3, y_train_mob6=y_train_mob6,
            X_valid=X_valid_arr, y_valid_mob3=y_valid_mob3, y_valid_mob6=y_valid_mob6,
            X_test=X_test_arr, y_test_mob3=y_test_mob3, y_test_mob6=y_test_mob6,
            feature_names=np.array(final_feature_names),
        )
        print(f"✅ 商业数据集已成功持久化保存至: {npz_save_path}")

    return {
        "X_train": X_train_arr,
        "y_train_mob3": y_train_mob3,
        "y_train_mob6": y_train_mob6,
        "X_valid": X_valid_arr,
        "y_valid_mob3": y_valid_mob3,
        "y_valid_mob6": y_valid_mob6,
        "X_test": X_test_arr,
        "y_test_mob3": y_test_mob3,
        "y_test_mob6": y_test_mob6,
        "feature_names": final_feature_names,
    }


def load_data(
    npz_path: Optional[str] = None,
    csv_path: Optional[str] = None,
    force_recompute: bool = False,
    dataset: str = "lending_club",
) -> Dict[str, Union[np.ndarray, list]]:
    """
    加载指定数据集的训练集、验证集和测试集 (缓存优先)。

    支持:
    - dataset='lending_club' (默认): Lending Club 公开数据集
    - dataset='business': 商业信贷数据集 (整合自 read_business_data.ipynb)
    """
    ds = normalize_dataset_name(dataset)
    if ds == "business":
        resolved_npz = npz_path or DEFAULT_BUSINESS_NPZ_PATH
        resolved_raw = csv_path or DEFAULT_BUSINESS_RAW_PATH
    else:
        resolved_npz = npz_path or DEFAULT_NPZ_PATH
        resolved_raw = csv_path or DEFAULT_RAW_CSV_PATH

    if os.path.exists(resolved_npz) and not force_recompute:
        print(f"📦 发现本地数据集缓存 [{ds}]: {resolved_npz}，正在直接加载...")
        with np.load(resolved_npz, allow_pickle=True) as data:
            k_train = "y_train_mob3" if "y_train_mob3" in data else "y_train_mob2"
            k_valid = "y_valid_mob3" if "y_valid_mob3" in data else "y_valid_mob2"
            k_test = "y_test_mob3" if "y_test_mob3" in data else "y_test_mob2"
            return {
                "X_train": data["X_train"].astype(np.float32),
                "y_train_mob3": data[k_train].astype(np.int64),
                "y_train_mob6": data["y_train_mob6"].astype(np.int64),
                "X_valid": data["X_valid"].astype(np.float32),
                "y_valid_mob3": data[k_valid].astype(np.int64),
                "y_valid_mob6": data["y_valid_mob6"].astype(np.int64),
                "X_test": data["X_test"].astype(np.float32),
                "y_test_mob3": data[k_test].astype(np.int64),
                "y_test_mob6": data["y_test_mob6"].astype(np.int64),
                "feature_names": data["feature_names"].tolist(),
            }

    print(f"🚀 未找到本地缓存 [{ds}] {resolved_npz} 或设置了 force_recompute=True，启动全量数据读取与特征工程...")
    if ds == "business":
        return process_business_dataset(raw_path=resolved_raw, npz_save_path=resolved_npz)
    return process_lending_club_dataset(csv_path=resolved_raw, npz_save_path=resolved_npz)


if __name__ == "__main__":
    print(f"JAX version: {jax.__version__}")
    print(f"JAX devices: {jax.devices()}")
    dataset = load_data()
    print("\n✅ 数据集加载/处理完成，概览:")
    for k, v in dataset.items():
        if isinstance(v, np.ndarray):
            print(f"  • {k}: shape={v.shape}, dtype={v.dtype}")
        else:
            print(f"  • {k}: 共 {len(v)} 个特征")
