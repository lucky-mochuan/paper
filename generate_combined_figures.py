import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

os.makedirs('results_imgs/combined_figures', exist_ok=True)

# 避免中文乱码
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

def extract_mean(val):
    if pd.isna(val) or val == '-': return 0.0
    if isinstance(val, str):
        if '±' in val:
            return float(val.split('±')[0].strip())
        elif '%' in val:
            # handle cases like 1/3 (33%) -> 33
            idx = val.find('(')
            if idx != -1:
                val = val[idx+1:val.find('%', idx)]
                return float(val)
            return float(val.replace('%', ''))
        elif '/' in val:
            # 2/3
            num, den = val.split()[0].split('/')
            return float(num) / float(den) * 100
        else:
            try:
                return float(val)
            except:
                return 0.0
    return float(val)

# Figure 5.1: Surrogate Comparison (table4_surrogate_comparison.csv)
df_surrogate = pd.read_csv('results_imgs/tables/table4_surrogate_comparison.csv')
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

methods = df_surrogate['方法'].tolist()
mae = df_surrogate['MAE [°C]'].apply(extract_mean).tolist()
mae_risk = df_surrogate['MAE_risk [°C]'].apply(extract_mean).tolist()
x = np.arange(len(methods))
width = 0.35

axes[0].bar(x - width/2, mae, width, label='MAE [°C]')
axes[0].bar(x + width/2, mae_risk, width, label='MAE_risk [°C]')
axes[0].set_xticks(x)
axes[0].set_xticklabels(methods, rotation=45, ha='right')
axes[0].set_title('5.1a: 场级误差对比')
axes[0].legend()

e_sigma = df_surrogate['E_sigma'].apply(extract_mean).tolist()
e_ec = df_surrogate['E_ec'].apply(extract_mean).tolist()
axes[1].bar(x - width/2, e_sigma, width, label='E_sigma')
axes[1].bar(x + width/2, e_ec, width, label='E_ec')
axes[1].set_xticks(x)
axes[1].set_xticklabels(methods, rotation=45, ha='right')
axes[1].set_title('5.1b: 均匀性指标误差对比')
axes[1].legend()

spearman = df_surrogate['Spearman'].apply(extract_mean).tolist()
axes[2].bar(x, spearman, width*1.5, color='orange')
axes[2].set_xticks(x)
axes[2].set_xticklabels(methods, rotation=45, ha='right')
axes[2].set_title('5.1c: Spearman 排序相关性')
axes[2].set_ylim(0.8, 1.02) # Zoom in for better view

plt.tight_layout()
plt.savefig('results_imgs/combined_figures/Figure_5.1_Surrogate_Comparison.png', dpi=300)
plt.close()

# Figure 5.2: Ablation (table5_ablation.csv)
df_ablation = pd.read_csv('results_imgs/tables/table5_ablation.csv')
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

ablation_methods = df_ablation['模型'].tolist()
x_ablation = np.arange(len(ablation_methods))

mae_ablation = df_ablation['MAE [°C]'].apply(extract_mean).tolist()
grad_rmse = df_ablation['Grad-RMSE'].apply(extract_mean).tolist()
axes[0].bar(x_ablation - width/2, mae_ablation, width, label='MAE [°C]')
axes[0].bar(x_ablation + width/2, grad_rmse, width, label='Grad-RMSE')
axes[0].set_xticks(x_ablation)
axes[0].set_xticklabels(ablation_methods, rotation=30, ha='right')
axes[0].set_title('5.2a: 场级与梯度误差')
axes[0].legend()

e_sigma_ablation = df_ablation['E_sigma'].apply(extract_mean).tolist()
e_ec_ablation = df_ablation['E_ec'].apply(extract_mean).tolist()
axes[1].bar(x_ablation - width/2, e_sigma_ablation, width, label='E_sigma')
axes[1].bar(x_ablation + width/2, e_ec_ablation, width, label='E_ec')
axes[1].set_xticks(x_ablation)
axes[1].set_xticklabels(ablation_methods, rotation=30, ha='right')
axes[1].set_title('5.2b: 均匀性指标误差')
axes[1].legend()

if 'Top-3 hit rate' in df_ablation.columns:
    top3 = df_ablation['Top-3 hit rate'].apply(extract_mean).tolist()
elif 'Top-3 hit' in df_ablation.columns:
    top3 = df_ablation['Top-3 hit'].apply(extract_mean).tolist()
else:
    top3 = [0] * len(ablation_methods)
axes[2].bar(x_ablation, top3, width*1.5, color='green')
axes[2].set_xticks(x_ablation)
axes[2].set_xticklabels(ablation_methods, rotation=30, ha='right')
axes[2].set_title('5.2c: Top-3 命中率 (%)')
axes[2].set_ylim(0, 110)

plt.tight_layout()
plt.savefig('results_imgs/combined_figures/Figure_5.2_Ablation.png', dpi=300)
plt.close()

# Figure 5.3: Calibration (table7_calibration.csv)
df_calib = pd.read_csv('results_imgs/tables/table7_calibration.csv')
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

calib_methods = df_calib['方法'].tolist()
x_calib = np.arange(len(calib_methods))

sensor_mae = df_calib['独立集 Sensor-MAE [°C]'].apply(extract_mean).tolist()
axes[0].bar(x_calib, sensor_mae, width*1.5, color='royalblue')
axes[0].set_xticks(x_calib)
axes[0].set_xticklabels(calib_methods, rotation=15, ha='right')
axes[0].set_title('5.3a: 实验校准 Sensor-MAE 对比')
axes[0].set_ylabel('MAE [°C]')

indep_esigma = df_calib['独立集 E_sigma'].apply(extract_mean).tolist()
axes[1].bar(x_calib, indep_esigma, width*1.5, color='crimson')
axes[1].set_xticks(x_calib)
axes[1].set_xticklabels(calib_methods, rotation=15, ha='right')
axes[1].set_title('5.3b: 独立验证 E_sigma 对比')

plt.tight_layout()
plt.savefig('results_imgs/combined_figures/Figure_5.3_Calibration.png', dpi=300)
plt.close()

# Figure 5.4: Uncertainty (table8_uncertainty.csv)
df_uncert = pd.read_csv('results_imgs/tables/table8_uncertainty.csv')
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

uncert_methods = df_uncert['模型'].tolist()
x_uncert = np.arange(len(uncert_methods))

cov_68 = df_uncert['68% Cov'].apply(extract_mean).tolist()
cov_95 = df_uncert['95% Cov'].apply(extract_mean).tolist()
axes[0].bar(x_uncert - width/2, cov_68, width, label='68% Cov')
axes[0].bar(x_uncert + width/2, cov_95, width, label='95% Cov')
axes[0].axhline(68, color='blue', linestyle='--', alpha=0.5)
axes[0].axhline(95, color='orange', linestyle='--', alpha=0.5)
axes[0].set_xticks(x_uncert)
axes[0].set_xticklabels(uncert_methods, rotation=15, ha='right')
axes[0].set_title('5.4a: 不确定性覆盖率对比 (%)')
axes[0].legend()

ece = df_uncert['ECE'].apply(extract_mean).tolist()
axes[1].bar(x_uncert, ece, width*1.5, color='purple')
axes[1].set_xticks(x_uncert)
axes[1].set_xticklabels(uncert_methods, rotation=15, ha='right')
axes[1].set_title('5.4b: 不确定性 ECE 对比 (越小越好)')

plt.tight_layout()
plt.savefig('results_imgs/combined_figures/Figure_5.4_Uncertainty.png', dpi=300)
plt.close()

# Figure 5.5: Optimization Strategys (table9_opt_compare.csv)
df_opt_compare = pd.read_csv('results_imgs/tables/table9_opt_compare.csv')
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

opt_methods = df_opt_compare['Optimizer'].tolist()
x_opt = np.arange(len(opt_methods))

feasible_rate = df_opt_compare['Feasible Rate'].apply(extract_mean).tolist() if 'Feasible Rate' in df_opt_compare.columns else df_opt_compare['Valid Feasible Rate'].apply(extract_mean).tolist()
axes[0].bar(x_opt, feasible_rate, width*1.5, color='teal')
axes[0].set_xticks(x_opt)
axes[0].set_xticklabels(opt_methods, rotation=0)
axes[0].set_title('5.5a: 优化策略验证可行率 (%)')
axes[0].set_ylim(0, 110)

mean_sigma = df_opt_compare['Mean Top-3 Sigma [°C]'].apply(extract_mean).tolist()
axes[1].bar(x_opt, mean_sigma, width*1.5, color='coral')
axes[1].set_xticks(x_opt)
axes[1].set_xticklabels(opt_methods, rotation=0)
axes[1].set_title('5.5b: 优化策略平均验证 Sigma [°C]')

plt.tight_layout()
plt.savefig('results_imgs/combined_figures/Figure_5.5_Optimizers.png', dpi=300)
plt.close()

# Figure 5.6: Optimization Surrogates (table10_optimization.csv)
df_opt_surrogate = pd.read_csv('results_imgs/tables/table10_optimization.csv')
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

opt_surrogates = df_opt_surrogate['Surrogate (qLogNEHVI)'].tolist()
x_optsurrs = np.arange(len(opt_surrogates))

valid_sigma = df_opt_surrogate['Mean Validated Sigma [°C]'].apply(extract_mean).tolist() if 'Mean Validated Sigma [°C]' in df_opt_surrogate.columns else df_opt_surrogate['Mean Valid Sigma [°C]'].apply(extract_mean).tolist()
axes[0].plot(x_optsurrs, valid_sigma, marker='o', linestyle='-', color='red', markersize=8)
axes[0].set_xticks(x_optsurrs)
axes[0].set_xticklabels(opt_surrogates, rotation=20, ha='right')
axes[0].set_title('5.6a: 代理模型候选验证 Sigma')
axes[0].set_ylabel('Mean Validated Sigma [°C]')
axes[0].grid(True, linestyle=':')

pred_valid_gap = df_opt_surrogate['Pred-Valid Gap [°C]'].apply(extract_mean).tolist()
axes[1].bar(x_optsurrs, pred_valid_gap, width*1.5, color='navy')
axes[1].set_xticks(x_optsurrs)
axes[1].set_xticklabels(opt_surrogates, rotation=20, ha='right')
axes[1].set_title('5.6b: 代理模型预测—验证差距')
axes[1].set_ylabel('Gap [°C]')

plt.tight_layout()
plt.savefig('results_imgs/combined_figures/Figure_5.6_Opt_Surrogates.png', dpi=300)
plt.close()

print("All combined figures 5.1 to 5.6 have been generated.")
