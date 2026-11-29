"""
Step 4: Head-to-Head Comparison, Lifetimes vs PyMC-Marketing
Compare parameters, predictions, CLV, P(alive), timing, and agreement
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import json
from pathlib import Path
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error

BASE_DIR = Path(__file__).parent

# ─── Load results ─────────────────────────────────────────────────────────────
with open(BASE_DIR / 'lifetimes_results.json') as f:
    lt_results = json.load(f)

with open(BASE_DIR / 'pymc_results.json') as f:
    pymc_results = json.load(f)

lt_customers = pd.read_parquet(BASE_DIR / 'lifetimes_customer_results.parquet')
pymc_customers = pd.read_parquet(BASE_DIR / 'pymc_customer_results.parquet')
lt_rfm_full = pd.read_parquet(BASE_DIR / 'lifetimes_rfm_full.parquet')

# Merge on customer_id for comparison
# Lifetimes has Customer ID as index
lt_customers_reset = lt_customers.reset_index()
lt_customers_reset = lt_customers_reset.rename(columns={'Customer ID': 'customer_id'})

# Merge
merged = pd.merge(
    lt_customers_reset[['customer_id', 'frequency', 'recency', 'T', 'monetary_value',
                         'predicted_purchases_180d', 'p_alive', 'expected_avg_profit', 'clv_6m']],
    pymc_customers[['customer_id', 'pymc_predicted_purchases_180d_mean', 'pymc_predicted_purchases_180d_std',
                     'pymc_p_alive_mean', 'pymc_p_alive_std',
                     'pymc_expected_spend_mean', 'pymc_expected_spend_std',
                     'pymc_clv_6m_mean', 'pymc_clv_6m_std']],
    on='customer_id',
    how='inner'
)

# Also merge full rfm for all customers (including freq=0)
lt_rfm_full_reset = lt_rfm_full.reset_index()
lt_rfm_full_reset = lt_rfm_full_reset.rename(columns={'Customer ID': 'customer_id'})

merged_all = pd.merge(
    lt_rfm_full_reset[['customer_id', 'frequency', 'recency', 'T', 'monetary_value',
                         'predicted_purchases_180d', 'p_alive', 'expected_avg_profit', 'clv_6m']],
    pymc_customers[['customer_id', 'pymc_predicted_purchases_180d_mean', 'pymc_p_alive_mean',
                     'pymc_expected_spend_mean', 'pymc_clv_6m_mean', 'pymc_clv_6m_std',
                     'pymc_value_180d_mean', 'pymc_value_180d_std']],
    on='customer_id',
    how='inner'
)

print(f"Merged repeat customers: {len(merged)}")
print(f"Merged all customers: {len(merged_all)}")

# ═══════════════════════════════════════════════════════════════════════════════
# 1. PARAMETER COMPARISON
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "="*70)
print("1. PARAMETER COMPARISON")
print("="*70)

# BG/NBD parameters
print("\n--- BG/NBD Parameters ---")
lt_bgf = lt_results['bgf_params']
pymc_bgf_mcmc = pymc_results['bgf_params_mcmc']
pymc_bgf_map = pymc_results['bgf_params_map']

# Note: 03_pymc_analysis.py overrides PyMC-Marketing's default hierarchical
# (phi_dropout/kappa_dropout) parameterization with flat HalfNormal priors on
# a, b, alpha, r, so both libraries fit the same four parameters and the
# comparison below is direct.
print(f"{'Parameter':<12} {'Lifetimes (MLE)':<20} {'PyMC MAP':<20} {'PyMC MCMC (mean)':<20}")
print("-"*72)

# Map PyMC params to Lifetimes params
# PyMC uses: alpha, r, a, b (+ phi_dropout, kappa_dropout for hierarchical)
for param in ['r', 'alpha', 'a', 'b']:
    lt_val = lt_bgf.get(param, 'N/A')
    pymc_map_val = pymc_bgf_map.get(param, 'N/A')
    pymc_mcmc_val = pymc_bgf_mcmc.get(param, 'N/A')
    if lt_val != 'N/A':
        print(f"{param:<12} {lt_val:<20.6f} {pymc_map_val:<20.6f} {pymc_mcmc_val:<20.6f}")

print("\nAll PyMC MCMC params:")
for k, v in pymc_bgf_mcmc.items():
    print(f"  {k}: {v:.6f}")

print("\nAll PyMC MAP params:")
for k, v in pymc_bgf_map.items():
    print(f"  {k}: {v:.6f}")

# Gamma-Gamma parameters
print("\n--- Gamma-Gamma Parameters ---")
lt_gg = lt_results['ggf_params']
pymc_gg = pymc_results['ggf_params_mcmc']

print(f"{'Parameter':<12} {'Lifetimes (MLE)':<20} {'PyMC MCMC (mean)':<20}")
print("-"*52)
for param in ['p', 'q', 'v']:
    lt_val = lt_gg.get(param, 'N/A')
    pymc_val = pymc_gg.get(param, 'N/A')
    if lt_val != 'N/A' and pymc_val != 'N/A':
        print(f"{param:<12} {lt_val:<20.6f} {pymc_val:<20.6f}")

# ═══════════════════════════════════════════════════════════════════════════════
# 2. PREDICTION COMPARISON (Customer-Level)
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "="*70)
print("2. PREDICTION COMPARISON (Customer-Level)")
print("="*70)

# --- Predicted Purchases ---
print("\n--- Predicted Purchases (180 days) ---")
pp_corr_pearson, _ = pearsonr(merged_all['predicted_purchases_180d'], merged_all['pymc_predicted_purchases_180d_mean'])
pp_corr_spearman, _ = spearmanr(merged_all['predicted_purchases_180d'], merged_all['pymc_predicted_purchases_180d_mean'])
pp_mae = mean_absolute_error(merged_all['predicted_purchases_180d'], merged_all['pymc_predicted_purchases_180d_mean'])
pp_rmse = np.sqrt(mean_squared_error(merged_all['predicted_purchases_180d'], merged_all['pymc_predicted_purchases_180d_mean']))

print(f"Pearson correlation:  {pp_corr_pearson:.6f}")
print(f"Spearman correlation: {pp_corr_spearman:.6f}")
print(f"MAE between libs:     {pp_mae:.4f}")
print(f"RMSE between libs:    {pp_rmse:.4f}")
print(f"Lifetimes mean:       {merged_all['predicted_purchases_180d'].mean():.4f}")
print(f"PyMC mean:            {merged_all['pymc_predicted_purchases_180d_mean'].mean():.4f}")

# --- P(alive) ---
# Headline stats are on REPEAT customers only: both libraries return
# p_alive = 1.0 identically (by formula) at frequency = 0, so pooling
# one-time buyers would inflate the agreement numbers.
print("\n--- P(Alive), repeat customers (frequency > 0) ---")
merged_repeat = merged_all[merged_all['frequency'] > 0]
pa_corr_pearson, _ = pearsonr(merged_repeat['p_alive'], merged_repeat['pymc_p_alive_mean'])
pa_corr_spearman, _ = spearmanr(merged_repeat['p_alive'], merged_repeat['pymc_p_alive_mean'])
pa_mae = mean_absolute_error(merged_repeat['p_alive'], merged_repeat['pymc_p_alive_mean'])

print(f"Pearson correlation:  {pa_corr_pearson:.6f}")
print(f"Spearman correlation: {pa_corr_spearman:.6f}")
print(f"MAE between libs:     {pa_mae:.4f}")
print(f"Lifetimes mean:       {merged_repeat['p_alive'].mean():.4f}")
print(f"PyMC mean:            {merged_repeat['pymc_p_alive_mean'].mean():.4f}")

pa_all_pearson, _ = pearsonr(merged_all['p_alive'], merged_all['pymc_p_alive_mean'])
pa_all_mae = mean_absolute_error(merged_all['p_alive'], merged_all['pymc_p_alive_mean'])
print(f"(all customers incl. frequency=0: r={pa_all_pearson:.6f}, MAE={pa_all_mae:.4f})")

# --- CLV ---
print(f"\n--- CLV (6 months), repeat customers only (n = {len(merged):,}) ---")
clv_corr_pearson, _ = pearsonr(merged['clv_6m'], merged['pymc_clv_6m_mean'])
clv_corr_spearman, _ = spearmanr(merged['clv_6m'], merged['pymc_clv_6m_mean'])
clv_mae = mean_absolute_error(merged['clv_6m'], merged['pymc_clv_6m_mean'])
clv_rmse = np.sqrt(mean_squared_error(merged['clv_6m'], merged['pymc_clv_6m_mean']))

print(f"Pearson correlation:  {clv_corr_pearson:.6f}")
print(f"Spearman correlation: {clv_corr_spearman:.6f}")
print(f"MAE between libs:     {clv_mae:.2f}")
print(f"RMSE between libs:    {clv_rmse:.2f}")
print(f"Lifetimes mean CLV:   {merged['clv_6m'].mean():.2f}")
print(f"PyMC mean CLV:        {merged['pymc_clv_6m_mean'].mean():.2f}")
print(f"Lifetimes median CLV: {merged['clv_6m'].median():.2f}")
print(f"PyMC median CLV:      {merged['pymc_clv_6m_mean'].median():.2f}")
print(f"Lifetimes total CLV:  {merged['clv_6m'].sum():.0f}")
print(f"PyMC total CLV:       {merged['pymc_clv_6m_mean'].sum():.0f}")

# Both libraries also score one-time buyers (population-mean spend per purchase).
clv_all_pearson, _ = pearsonr(merged_all['clv_6m'], merged_all['pymc_clv_6m_mean'])
clv_all_spearman, _ = spearmanr(merged_all['clv_6m'], merged_all['pymc_clv_6m_mean'])
clv_all_mae = mean_absolute_error(merged_all['clv_6m'], merged_all['pymc_clv_6m_mean'])
print(f"\n--- CLV (6 months), all customers incl. one-time buyers (n = {len(merged_all):,}) ---")
print(f"Pearson r={clv_all_pearson:.6f}, Spearman r={clv_all_spearman:.6f}, MAE={clv_all_mae:.2f}")
print(f"Lifetimes mean CLV: {merged_all['clv_6m'].mean():.2f}, PyMC mean CLV: {merged_all['pymc_clv_6m_mean'].mean():.2f}")

# --- Expected Spend ---
print("\n--- Expected Average Spend (Repeat Customers) ---")
es_corr_pearson, _ = pearsonr(merged['expected_avg_profit'], merged['pymc_expected_spend_mean'])
es_corr_spearman, _ = spearmanr(merged['expected_avg_profit'], merged['pymc_expected_spend_mean'])
es_mae = mean_absolute_error(merged['expected_avg_profit'], merged['pymc_expected_spend_mean'])

print(f"Pearson correlation:  {es_corr_pearson:.6f}")
print(f"Spearman correlation: {es_corr_spearman:.6f}")
print(f"MAE between libs:     {es_mae:.2f}")
print(f"Lifetimes mean:       {merged['expected_avg_profit'].mean():.2f}")
print(f"PyMC mean:            {merged['pymc_expected_spend_mean'].mean():.2f}")

# --- Paired differences (PyMC minus Lifetimes, customer by customer) ---
# The two libraries score the SAME customers, so agreement is a question about
# the per-customer differences, not about two independent samples.
def paired_diff(pymc_vals, lt_vals):
    d = np.asarray(pymc_vals) - np.asarray(lt_vals)
    return {
        'n': int(len(d)),
        'mean_diff': float(d.mean()),
        'sd_diff': float(d.std(ddof=1)),
        'q025_diff': float(np.quantile(d, 0.025)),
        'q975_diff': float(np.quantile(d, 0.975)),
        'median_abs_diff': float(np.median(np.abs(d))),
        'max_abs_diff': float(np.abs(d).max()),
    }

paired = {
    'predicted_purchases_all': paired_diff(merged_all['pymc_predicted_purchases_180d_mean'], merged_all['predicted_purchases_180d']),
    'p_alive_repeat': paired_diff(merged_repeat['pymc_p_alive_mean'], merged_repeat['p_alive']),
    'expected_spend_repeat': paired_diff(merged['pymc_expected_spend_mean'], merged['expected_avg_profit']),
    'clv_repeat': paired_diff(merged['pymc_clv_6m_mean'], merged['clv_6m']),
    'clv_all': paired_diff(merged_all['pymc_clv_6m_mean'], merged_all['clv_6m']),
}
gap = (merged_all['pymc_clv_6m_mean'] - merged_all['clv_6m']).abs()
gap_row = merged_all.loc[gap.idxmax()]
paired['clv_all']['largest_gap_customer'] = {
    'lifetimes_clv': float(gap_row['clv_6m']),
    'pymc_clv': float(gap_row['pymc_clv_6m_mean']),
    'lifetimes_clv_rank': int((merged_all['clv_6m'] > gap_row['clv_6m']).sum() + 1),
}
print("\n--- Paired differences, PyMC minus Lifetimes ---")
print(f"{'Quantity':<26} {'n':>6} {'mean':>10} {'2.5%':>10} {'97.5%':>10} {'median |d|':>11} {'max |d|':>10}")
for k, v in paired.items():
    print(f"{k:<26} {v['n']:>6} {v['mean_diff']:>10.4f} {v['q025_diff']:>10.4f} {v['q975_diff']:>10.4f} "
          f"{v['median_abs_diff']:>11.4f} {v['max_abs_diff']:>10.4f}")

# --- Ranking Agreement ---
print("\n--- Ranking Agreement (Top 50 Customers) ---")
lt_top50 = set(merged.nlargest(50, 'clv_6m')['customer_id'])
pymc_top50 = set(merged.nlargest(50, 'pymc_clv_6m_mean')['customer_id'])
overlap = len(lt_top50 & pymc_top50)
print(f"Top 50 CLV overlap: {overlap}/50 ({overlap/50*100:.0f}%)")

lt_top100 = set(merged.nlargest(100, 'clv_6m')['customer_id'])
pymc_top100 = set(merged.nlargest(100, 'pymc_clv_6m_mean')['customer_id'])
overlap100 = len(lt_top100 & pymc_top100)
print(f"Top 100 CLV overlap: {overlap100}/100 ({overlap100/100*100:.0f}%)")

# Rank correlation
merged['lt_clv_rank'] = (-merged['clv_6m']).rank()  # rank 1 = highest CLV
merged['pymc_clv_rank'] = (-merged['pymc_clv_6m_mean']).rank()
rank_corr, _ = spearmanr(merged['lt_clv_rank'], merged['pymc_clv_rank'])
print(f"Rank correlation (Spearman): {rank_corr:.6f}")

# ═══════════════════════════════════════════════════════════════════════════════
# 3. TIMING COMPARISON
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "="*70)
print("3. TIMING COMPARISON")
print("="*70)

print(f"\n{'Operation':<35} {'Lifetimes':<15} {'PyMC MAP':<15} {'PyMC MCMC':<15} {'Ratio (MCMC/LT)':<15}")
print("-"*95)
print(f"{'BG/NBD Fit':<35} {lt_results['fit_time_bgf']:<15.3f} {pymc_results['fit_time_bgf_map']:<15.1f} {pymc_results['fit_time_bgf_mcmc']:<15.1f} {pymc_results['fit_time_bgf_mcmc']/lt_results['fit_time_bgf']:<15.0f}")
print(f"{'Gamma-Gamma Fit':<35} {lt_results['fit_time_gg']:<15.3f} {'N/A':<15} {pymc_results['fit_time_gg_mcmc']:<15.1f} {pymc_results['fit_time_gg_mcmc']/lt_results['fit_time_gg']:<15.0f}")
lt_clv_time = lt_results.get('clv_time')
lt_clv_str = f"{lt_clv_time:.3f}" if lt_clv_time is not None else "n/a"
clv_ratio = (f"{pymc_results['clv_computation_time'] / lt_clv_time:<15.0f}"
             if lt_clv_time else f"{'N/A':<15}")
print(f"{'CLV Computation':<35} {lt_clv_str:<15} {'N/A':<15} {pymc_results['clv_computation_time']:<15.1f} {clv_ratio}")

# ═══════════════════════════════════════════════════════════════════════════════
# 4. VISUALIZATIONS
# ═══════════════════════════════════════════════════════════════════════════════

# 1. Predicted Purchases scatter
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('Lifetimes vs PyMC-Marketing: Head-to-Head Comparison', fontsize=16, fontweight='bold')

ax = axes[0]
ax.scatter(merged_all['predicted_purchases_180d'], merged_all['pymc_predicted_purchases_180d_mean'],
           alpha=0.2, s=10, color='#2196F3')
max_val = max(merged_all['predicted_purchases_180d'].max(), merged_all['pymc_predicted_purchases_180d_mean'].max())
ax.plot([0, max_val], [0, max_val], 'r--', linewidth=2, label='y=x')
ax.set_xlabel('Lifetimes')
ax.set_ylabel('PyMC-Marketing')
ax.set_title(f'Predicted Purchases (180d)\nr={pp_corr_pearson:.4f}', fontweight='bold')
ax.legend()

ax = axes[1]
ax.scatter(merged_all['p_alive'], merged_all['pymc_p_alive_mean'],
           alpha=0.2, s=10, color='#4CAF50')
ax.plot([0, 1], [0, 1], 'r--', linewidth=2, label='y=x')
ax.set_xlabel('Lifetimes')
ax.set_ylabel('PyMC-Marketing')
ax.set_title(f'P(Alive)\nr={pa_corr_pearson:.4f} (repeat customers)', fontweight='bold')
ax.legend()

ax = axes[2]
ax.scatter(merged['clv_6m'], merged['pymc_clv_6m_mean'],
           alpha=0.2, s=10, color='#FF9800')
max_val = max(merged['clv_6m'].max(), merged['pymc_clv_6m_mean'].max())
ax.plot([0, max_val], [0, max_val], 'r--', linewidth=2, label='y=x')
ax.set_xlabel('Lifetimes')
ax.set_ylabel('PyMC-Marketing')
ax.set_title(f'CLV (6 months), repeat customers\nr={clv_corr_pearson:.4f}', fontweight='bold')
ax.legend()

plt.tight_layout()
plt.savefig(BASE_DIR / 'comparison_scatter.png', dpi=150, bbox_inches='tight')
plt.close()

# 2. Distribution comparison
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Distribution Comparison: Lifetimes vs PyMC-Marketing', fontsize=16, fontweight='bold')

# Predicted purchases
ax = axes[0, 0]
bins = np.linspace(0, 10, 50)
ax.hist(merged_all['predicted_purchases_180d'].clip(upper=10), bins=bins, alpha=0.6, color='#2196F3', label='Lifetimes', density=True)
ax.hist(merged_all['pymc_predicted_purchases_180d_mean'].clip(upper=10), bins=bins, alpha=0.6, color='#FF5722', label='PyMC', density=True)
ax.set_title('Predicted Purchases (180d)', fontweight='bold')
ax.legend()

# P(alive)
ax = axes[0, 1]
bins = np.linspace(0, 1, 50)
ax.hist(merged_all['p_alive'], bins=bins, alpha=0.6, color='#2196F3', label='Lifetimes', density=True)
ax.hist(merged_all['pymc_p_alive_mean'], bins=bins, alpha=0.6, color='#FF5722', label='PyMC', density=True)
ax.set_title('P(Alive)', fontweight='bold')
ax.legend()

# CLV
ax = axes[1, 0]
q95 = max(merged['clv_6m'].quantile(0.95), merged['pymc_clv_6m_mean'].quantile(0.95))
bins = np.linspace(0, q95, 50)
ax.hist(merged['clv_6m'].clip(upper=q95), bins=bins, alpha=0.6, color='#2196F3', label='Lifetimes', density=True)
ax.hist(merged['pymc_clv_6m_mean'].clip(upper=q95), bins=bins, alpha=0.6, color='#FF5722', label='PyMC', density=True)
ax.set_title('CLV (6 months)', fontweight='bold')
ax.set_xlabel('£')
ax.legend()

# Expected spend
ax = axes[1, 1]
q95 = max(merged['expected_avg_profit'].quantile(0.95), merged['pymc_expected_spend_mean'].quantile(0.95))
bins = np.linspace(0, q95, 50)
ax.hist(merged['expected_avg_profit'].clip(upper=q95), bins=bins, alpha=0.6, color='#2196F3', label='Lifetimes', density=True)
ax.hist(merged['pymc_expected_spend_mean'].clip(upper=q95), bins=bins, alpha=0.6, color='#FF5722', label='PyMC', density=True)
ax.set_title('Expected Avg Spend', fontweight='bold')
ax.set_xlabel('£')
ax.legend()

plt.tight_layout()
plt.savefig(BASE_DIR / 'comparison_distributions.png', dpi=150, bbox_inches='tight')
plt.close()

# 3. Difference analysis
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Prediction Differences: PyMC minus Lifetimes', fontsize=16, fontweight='bold')

ax = axes[0]
diff_pp = merged_all['pymc_predicted_purchases_180d_mean'] - merged_all['predicted_purchases_180d']
ax.hist(diff_pp.clip(-2, 2), bins=50, color='#9C27B0', edgecolor='white', alpha=0.85)
ax.axvline(0, color='red', linestyle='--')
ax.axvline(diff_pp.mean(), color='blue', linestyle='--', label=f'Mean={diff_pp.mean():.3f}')
ax.set_title('Predicted Purchases Diff', fontweight='bold')
ax.set_xlabel('PyMC minus Lifetimes')
ax.legend()

ax = axes[1]
diff_pa = merged_all['pymc_p_alive_mean'] - merged_all['p_alive']
ax.hist(diff_pa.clip(-0.3, 0.3), bins=50, color='#009688', edgecolor='white', alpha=0.85)
ax.axvline(0, color='red', linestyle='--')
ax.axvline(diff_pa.mean(), color='blue', linestyle='--', label=f'Mean={diff_pa.mean():.4f}')
ax.set_title('P(Alive) Diff', fontweight='bold')
ax.set_xlabel('PyMC minus Lifetimes')
ax.legend()

ax = axes[2]
diff_clv = merged['pymc_clv_6m_mean'] - merged['clv_6m']
ax.hist(diff_clv.clip(-500, 500), bins=50, color='#FF5722', edgecolor='white', alpha=0.85)
ax.axvline(0, color='red', linestyle='--')
ax.axvline(diff_clv.mean(), color='blue', linestyle='--', label=f'Mean={diff_clv.mean():.1f}')
ax.set_title('CLV Diff (repeat customers)', fontweight='bold')
ax.set_xlabel('PyMC minus Lifetimes (£)')
ax.legend()

plt.tight_layout()
plt.savefig(BASE_DIR / 'comparison_differences.png', dpi=150, bbox_inches='tight')
plt.close()

# 4. Rank comparison
fig, ax = plt.subplots(figsize=(8, 8))
ax.scatter(merged['lt_clv_rank'], merged['pymc_clv_rank'], alpha=0.15, s=10, color='#3F51B5')
ax.plot([0, len(merged)], [0, len(merged)], 'r--', linewidth=2, label='Perfect agreement')
ax.set_xlabel('Lifetimes CLV Rank')
ax.set_ylabel('PyMC CLV Rank')
ax.set_title(f'Customer CLV Ranking Agreement\nSpearman r = {rank_corr:.4f}', fontsize=14, fontweight='bold')
ax.legend()
plt.tight_layout()
plt.savefig(BASE_DIR / 'comparison_rankings.png', dpi=150, bbox_inches='tight')
plt.close()

# 5. Parameter uncertainty vs predictive uncertainty
# PyMC-Marketing's posterior SD of a customer's CLV describes uncertainty about
# the customer's EXPECTED value given the model (parameter uncertainty). What
# the customer actually spends also varies around that expectation (predictive
# uncertainty): whether they are still active, how many purchases they make,
# and how much each one is worth. With thousands of customers the parameters
# are pinned down tightly, so the first is small; the second is not.
#
# Predictive simulation under the BG/NBD + Gamma-Gamma model, conditional on each
# customer's history (x, t_x, T, m), using the Lifetimes point estimates:
#   alive ~ Bernoulli(P(alive));  given alive, lambda ~ Gamma(r + x, alpha + T)
#   and the dropout probability p ~ Beta(a, b + x); future purchases arrive at
#   rate lambda and the customer drops out after each one with probability p;
#   nu ~ Gamma(p_gg * x + q, v + x * m) and each purchase is worth
#   Gamma(p_gg, nu), so n purchases are worth Gamma(n * p_gg, nu) in total.
HORIZON_DAYS = 180
N_SIM = 1000
rng = np.random.default_rng(42)
bg = lt_results['bgf_params']
gg_params = lt_results['ggf_params']
sim = merged_all[['customer_id', 'frequency', 'recency', 'T', 'monetary_value', 'p_alive',
                  'predicted_purchases_180d', 'expected_avg_profit']].reset_index(drop=True)
x = sim['frequency'].to_numpy()[:, None]
T_ = sim['T'].to_numpy()[:, None]
m = sim['monetary_value'].to_numpy()[:, None]
shape = (len(sim), N_SIM)
alive = rng.random(shape) < sim['p_alive'].to_numpy()[:, None]
lam = rng.gamma(bg['r'] + x, 1.0 / (bg['alpha'] + T_), size=shape)
drop_p = rng.beta(bg['a'], bg['b'] + x, size=shape)
n_purch = np.zeros(shape, dtype=np.int64)
t_now = np.zeros(shape)
active = alive.copy()
while active.any():
    idx = np.nonzero(active)
    t_now[idx] += rng.exponential(1.0 / lam[idx])
    in_window = t_now[idx] <= HORIZON_DAYS
    n_purch[idx[0][in_window], idx[1][in_window]] += 1
    dropped = rng.random(len(idx[0])) < drop_p[idx]
    still = in_window & ~dropped
    active[:] = False
    active[idx[0][still], idx[1][still]] = True
nu = rng.gamma(gg_params['p'] * x + gg_params['q'], 1.0 / (gg_params['v'] + x * m), size=shape)
spend = np.where(n_purch > 0, rng.gamma(np.maximum(n_purch * gg_params['p'], 1e-12), 1.0 / nu), 0.0)
sim['pred_mean'] = spend.mean(axis=1)
sim['pred_sd'] = spend.std(axis=1)
sim['pred_q05'] = np.quantile(spend, 0.05, axis=1)
sim['pred_q95'] = np.quantile(spend, 0.95, axis=1)
sim['purch_mean'] = n_purch.mean(axis=1)
analytic_value = sim['predicted_purchases_180d'] * sim['expected_avg_profit']
sim = sim.merge(merged_all[['customer_id', 'pymc_value_180d_mean', 'pymc_value_180d_std']], on='customer_id')
param_sd = sim['pymc_value_180d_std']
ratio = sim['pred_sd'] / param_sd
print("\n--- Parameter vs predictive uncertainty (undiscounted 180-day value, all customers) ---")
print(f"Simulation check: mean simulated purchases {sim['purch_mean'].mean():.4f} vs analytic "
      f"{sim['predicted_purchases_180d'].mean():.4f}; mean simulated value £{sim['pred_mean'].mean():.2f} "
      f"vs analytic £{analytic_value.mean():.2f}")
print(f"Median parameter SD (PyMC posterior):   £{param_sd.median():.2f}")
print(f"Median predictive SD (simulation):      £{sim['pred_sd'].median():.2f}")
print(f"Median ratio predictive SD / parameter SD: {ratio.median():.0f}")
print(f"Share of customers whose simulated 180-day spend is £0 in at least half of the draws: "
      f"{(np.mean(spend == 0, axis=1) >= 0.5).mean():.1%}")

uncertainty = {
    'horizon_days': HORIZON_DAYS,
    'n_simulations_per_customer': N_SIM,
    'n_customers': int(len(sim)),
    'sim_mean_purchases': float(sim['purch_mean'].mean()),
    'analytic_mean_purchases': float(sim['predicted_purchases_180d'].mean()),
    'sim_mean_value': float(sim['pred_mean'].mean()),
    'analytic_mean_value': float(analytic_value.mean()),
    'median_parameter_sd': float(param_sd.median()),
    'median_predictive_sd': float(sim['pred_sd'].median()),
    'median_ratio_predictive_to_parameter_sd': float(ratio.median()),
    'median_pymc_clv_6m_posterior_sd': float(merged_all['pymc_clv_6m_std'].median()),
    'share_zero_in_half_or_more_draws': float((np.mean(spend == 0, axis=1) >= 0.5).mean()),
}

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('Parameter Uncertainty vs Predictive Uncertainty (180-day value)', fontsize=16, fontweight='bold')

ax = axes[0]
top30 = sim.nlargest(30, 'pymc_value_180d_mean').reset_index(drop=True)
xs = np.arange(len(top30))
ax.vlines(xs, top30['pred_q05'], top30['pred_q95'], color='#BDBDBD', linewidth=6,
          label='Predictive 90% interval (simulation)')
ax.errorbar(xs, top30['pymc_value_180d_mean'], yerr=2 * top30['pymc_value_180d_std'], fmt='o',
            color='#FF5722', capsize=3, markersize=4, label='PyMC posterior mean ± 2 SD (parameters)')
ax.set_xlabel('Customer (top 30 by expected value)')
ax.set_ylabel('180-day value (£)')
ax.set_title('Top 30 customers', fontweight='bold')
ax.legend(fontsize=9)

ax = axes[1]
bins = np.logspace(-1, 5, 60)
ax.hist(param_sd.clip(lower=0.1), bins=bins, alpha=0.6, color='#FF5722', label=f'Parameter SD (median £{param_sd.median():.2f})')
ax.hist(sim['pred_sd'].clip(lower=0.1), bins=bins, alpha=0.6, color='#607D8B', label=f'Predictive SD (median £{sim["pred_sd"].median():.0f})')
ax.set_xscale('log')
ax.set_xlabel('Standard deviation of 180-day value (£, log scale)')
ax.set_ylabel('Customers')
ax.set_title('All customers', fontweight='bold')
ax.legend(fontsize=9)

plt.tight_layout()
plt.savefig(BASE_DIR / 'comparison_uncertainty.png', dpi=150, bbox_inches='tight')
plt.close()

# 6. Segment-level comparison
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('Segment-Level Agreement', fontsize=16, fontweight='bold')

# By frequency bucket
merged_all['freq_bucket'] = pd.cut(merged_all['frequency'], bins=[-1, 0, 2, 5, 10, 20, 300], 
                                    labels=['0', '1-2', '3-5', '6-10', '11-20', '20+'])
seg = merged_all.groupby('freq_bucket', observed=True).agg(
    lt_pp=('predicted_purchases_180d', 'mean'),
    pymc_pp=('pymc_predicted_purchases_180d_mean', 'mean'),
    lt_pa=('p_alive', 'mean'),
    pymc_pa=('pymc_p_alive_mean', 'mean'),
).reset_index()

ax = axes[0]
x = range(len(seg))
width = 0.35
ax.bar([i - width/2 for i in x], seg['lt_pp'], width, color='#2196F3', label='Lifetimes', alpha=0.8)
ax.bar([i + width/2 for i in x], seg['pymc_pp'], width, color='#FF5722', label='PyMC', alpha=0.8)
ax.set_xticks(x)
ax.set_xticklabels(seg['freq_bucket'])
ax.set_xlabel('Frequency Bucket')
ax.set_ylabel('Mean Predicted Purchases (180d)')
ax.set_title('Predicted Purchases by Segment', fontweight='bold')
ax.legend()

ax = axes[1]
ax.bar([i - width/2 for i in x], seg['lt_pa'], width, color='#2196F3', label='Lifetimes', alpha=0.8)
ax.bar([i + width/2 for i in x], seg['pymc_pa'], width, color='#FF5722', label='PyMC', alpha=0.8)
ax.set_xticks(x)
ax.set_xticklabels(seg['freq_bucket'])
ax.set_xlabel('Frequency Bucket')
ax.set_ylabel('Mean P(Alive)')
ax.set_title('P(Alive) by Segment', fontweight='bold')
ax.legend()

plt.tight_layout()
plt.savefig(BASE_DIR / 'comparison_segments.png', dpi=150, bbox_inches='tight')
plt.close()

print("\nAll comparison visualizations saved.")

# ═══════════════════════════════════════════════════════════════════════════════
# SAVE COMPARISON SUMMARY
# ═══════════════════════════════════════════════════════════════════════════════

comparison_summary = {
    'predicted_purchases': {
        'pearson_r': pp_corr_pearson,
        'spearman_r': pp_corr_spearman,
        'mae': pp_mae,
        'rmse': pp_rmse,
        'lt_mean': merged_all['predicted_purchases_180d'].mean(),
        'pymc_mean': merged_all['pymc_predicted_purchases_180d_mean'].mean(),
    },
    'p_alive_repeat_customers': {
        'pearson_r': pa_corr_pearson,
        'spearman_r': pa_corr_spearman,
        'mae': pa_mae,
        'lt_mean': merged_repeat['p_alive'].mean(),
        'pymc_mean': merged_repeat['pymc_p_alive_mean'].mean(),
        'note': 'frequency > 0 only; both libraries return p_alive = 1.0 identically at frequency = 0',
    },
    'p_alive_all_customers': {
        'pearson_r': pa_all_pearson,
        'mae': pa_all_mae,
    },
    'clv': {
        'population': 'repeat customers only (frequency > 0)',
        'n': int(len(merged)),
        'pearson_r': clv_corr_pearson,
        'spearman_r': clv_corr_spearman,
        'mae': clv_mae,
        'rmse': clv_rmse,
        'lt_mean': merged['clv_6m'].mean(),
        'pymc_mean': merged['pymc_clv_6m_mean'].mean(),
        'lt_total': merged['clv_6m'].sum(),
        'pymc_total': merged['pymc_clv_6m_mean'].sum(),
    },
    'clv_all_customers': {
        'n': int(len(merged_all)),
        'pearson_r': clv_all_pearson,
        'spearman_r': clv_all_spearman,
        'mae': clv_all_mae,
        'lt_mean': merged_all['clv_6m'].mean(),
        'pymc_mean': merged_all['pymc_clv_6m_mean'].mean(),
    },
    'expected_spend_repeat_customers': {
        'pearson_r': es_corr_pearson,
        'spearman_r': es_corr_spearman,
        'mae': es_mae,
    },
    'ranking': {
        'top50_overlap': overlap,
        'top100_overlap': overlap100,
        'rank_spearman': rank_corr,
    },
    'paired_differences_pymc_minus_lifetimes': paired,
    'uncertainty': uncertainty,
    'timing_seconds': {
        'lifetimes_bgf_fit': lt_results['fit_time_bgf'],
        'lifetimes_gg_fit': lt_results['fit_time_gg'],
        'lifetimes_clv': lt_results['clv_time'],
        'pymc_bgf_map': pymc_results['fit_time_bgf_map'],
        'pymc_bgf_mcmc': pymc_results['fit_time_bgf_mcmc'],
        'pymc_gg_mcmc': pymc_results['fit_time_gg_mcmc'],
        'pymc_clv': pymc_results['clv_computation_time'],
    },
}

with open(BASE_DIR / 'comparison_summary.json', 'w') as f:
    json.dump(comparison_summary, f, indent=2, default=str)

print("Comparison summary saved.")
print("Done!")
