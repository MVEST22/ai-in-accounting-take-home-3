import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
import statsmodels.api as sm
from statsmodels.regression.mixed_linear_model import MixedLM
import warnings
warnings.filterwarnings('ignore')
import os
from scipy.stats import norm

os.makedirs(r'C:\AgenticBootstrap-main\examples\issp\results_retry\anti\run_01', exist_ok=True)
df = pd.read_csv(r'C:\AgenticBootstrap-main\examples\issp\data\data_clean.csv', low_memory=False)
df['socx_oecd'] = pd.to_numeric(df['socx_oecd'], errors='coerce')
df['country_fe'] = df['iso_country'].astype(str)
df['wave_fe'] = df['wave'].astype(str)
df['welfare_index'] = df[['jobs','healthcare','old_age','unemployed','income_diff','housing']].mean(axis=1)

# Country-wave aggregates for first-differencing
cw = df.groupby(['iso_country','year']).agg(
    welfare_index=('welfare_index','mean'),
    jobs=('jobs','mean'),
    healthcare=('healthcare','mean'),
    migstock_wb=('migstock_wb','first'),
    migstock_un=('migstock_un','first'),
    mignet_un=('mignet_un','first'),
    log_gdp=('log_gdp','first'),
    wdi_unempilo=('wdi_unempilo','first'),
    ginid_solt=('ginid_solt','first'),
    al_ethnic=('al_ethnic','first'),
    socx_oecd=('socx_oecd','first'),
).reset_index()
cw = cw.sort_values(['iso_country','year'])
cw['country_fe'] = cw['iso_country'].astype(str)
cw['wave_fe'] = cw['year'].astype(str)
cw['d_welfare'] = cw.groupby('iso_country')['welfare_index'].diff()
cw['d_jobs'] = cw.groupby('iso_country')['jobs'].diff()
cw['d_migstock'] = cw.groupby('iso_country')['migstock_wb'].diff()
cw['d_migstock_un'] = cw.groupby('iso_country')['migstock_un'].diff()
cw['d_loggdp'] = cw.groupby('iso_country')['log_gdp'].diff()
cw['d_unemp'] = cw.groupby('iso_country')['wdi_unempilo'].diff()

print("d_migstock stats:", cw['d_migstock'].describe())
print("First-diff N:", cw.dropna(subset=['d_welfare','d_migstock']).shape[0])

results = []
model_id = 1

def save_result(dep_var, imm_var, model_type, controls, raw_coef, raw_se, raw_pval, n_obs, countries, waves, notes=''):
    global model_id
    ame = -raw_coef
    ame_se = abs(raw_se)
    results.append({
        'model_id': f'r7_m{model_id}',
        'ame': round(ame, 6),
        'ame_se': round(ame_se, 6),
        'ame_pvalue': round(float(raw_pval), 6),
        'dep_var': dep_var,
        'immigration_measure': imm_var,
        'model_type': model_type,
        'countries': countries,
        'waves': waves,
        'controls': controls,
        'n_obs': int(n_obs),
        'notes': notes
    })
    print(f"r7_m{model_id}: {dep_var}~{imm_var} AME={ame:.5f} SE={ame_se:.5f} p={float(raw_pval):.4f} n={n_obs}")
    model_id += 1

# M1: First differences, aggregate level, welfare_index ~ d_migstock, no controls
sub = cw.dropna(subset=['d_welfare','d_migstock'])
try:
    m = smf.ols('d_welfare ~ d_migstock', data=sub).fit(cov_type='HC1')
    save_result('d_welfare_index','d_migstock_wb','OLS_first_diff','none',
                m.params['d_migstock'], m.bse['d_migstock'], m.pvalues['d_migstock'],
                m.nobs, sub['iso_country'].nunique(), sub['year'].nunique(),
                'Aggregate first differences, bivariate')
except Exception as e: print(f"M1 failed: {e}"); model_id += 1

# M2: First differences with d_loggdp + d_unemp + wave FE
sub = cw.dropna(subset=['d_welfare','d_migstock','d_loggdp','d_unemp'])
try:
    m = smf.ols('d_welfare ~ d_migstock + d_loggdp + d_unemp + C(wave_fe)', data=sub).fit(cov_type='HC1')
    save_result('d_welfare_index','d_migstock_wb','OLS_first_diff_controls','gdp+unemp+wave_FE',
                m.params['d_migstock'], m.bse['d_migstock'], m.pvalues['d_migstock'],
                m.nobs, sub['iso_country'].nunique(), sub['year'].nunique(),
                'Aggregate first differences + macro controls')
except Exception as e: print(f"M2 failed: {e}"); model_id += 1

# M3: First differences, jobs
sub = cw.dropna(subset=['d_jobs','d_migstock'])
try:
    m = smf.ols('d_jobs ~ d_migstock + C(wave_fe)', data=sub).fit(cov_type='HC1')
    save_result('d_jobs','d_migstock_wb','OLS_first_diff_wave_FE','wave_FE',
                m.params['d_migstock'], m.bse['d_migstock'], m.pvalues['d_migstock'],
                m.nobs, sub['iso_country'].nunique(), sub['year'].nunique(),
                'Jobs aggregate first diff + wave FE')
except Exception as e: print(f"M3 failed: {e}"); model_id += 1

# M4: High-immigration countries (above median migstock_wb), welfare_index, country+wave FE
mig_med = df['migstock_wb'].median()
sub = df[df['migstock_wb'] > mig_med].dropna(subset=['welfare_index','migstock_wb','age','educ','female','employed'])
try:
    m = smf.ols('welfare_index ~ migstock_wb + age + educ + female + employed + C(country_fe) + C(wave_fe)', data=sub).fit(cov_type='cluster', cov_kwds={'groups': sub['iso_country']})
    save_result('welfare_index','migstock_wb','OLS_country_wave_FE_highmig','indiv+country_FE+wave_FE',
                m.params['migstock_wb'], m.bse['migstock_wb'], m.pvalues['migstock_wb'],
                m.nobs, sub['iso_country'].nunique(), sub['wave'].nunique(),
                f'High-mig countries only (above median={mig_med:.1f}%)')
except Exception as e: print(f"M4 failed: {e}"); model_id += 1

# M5: Low-immigration countries (below median), welfare_index, country+wave FE
sub = df[df['migstock_wb'] <= mig_med].dropna(subset=['welfare_index','migstock_wb','age','educ','female','employed'])
try:
    m = smf.ols('welfare_index ~ migstock_wb + age + educ + female + employed + C(country_fe) + C(wave_fe)', data=sub).fit(cov_type='cluster', cov_kwds={'groups': sub['iso_country']})
    save_result('welfare_index','migstock_wb','OLS_country_wave_FE_lowmig','indiv+country_FE+wave_FE',
                m.params['migstock_wb'], m.bse['migstock_wb'], m.pvalues['migstock_wb'],
                m.nobs, sub['iso_country'].nunique(), sub['wave'].nunique(),
                f'Low-mig countries only (below median={mig_med:.1f}%)')
except Exception as e: print(f"M5 failed: {e}"); model_id += 1

# M6: Western Europe + traditional settler countries, welfare_index, country+wave FE
western = [36,40,56,124,203,208,246,250,276,348,372,380,528,554,578,616,620,724,752,756,826,840]
sub = df[df['iso_country'].isin(western)].dropna(subset=['welfare_index','migstock_wb','age','educ','female','employed'])
try:
    m = smf.ols('welfare_index ~ migstock_wb + age + educ + female + employed + C(country_fe) + C(wave_fe)', data=sub).fit(cov_type='cluster', cov_kwds={'groups': sub['iso_country']})
    save_result('welfare_index','migstock_wb','OLS_country_wave_FE_western','indiv+country_FE+wave_FE',
                m.params['migstock_wb'], m.bse['migstock_wb'], m.pvalues['migstock_wb'],
                m.nobs, sub['iso_country'].nunique(), sub['wave'].nunique(),
                'Western Europe + North America + Oceania only')
except Exception as e: print(f"M6 failed: {e}"); model_id += 1

# M7: 2016 cross-section, jobs, full macro controls
sub = df[df['year']==2016].dropna(subset=['jobs','migstock_wb','age','educ','female','employed','log_gdp','wdi_unempilo','ginid_solt'])
try:
    m = smf.ols('jobs ~ migstock_wb + age + educ + female + employed + log_gdp + wdi_unempilo + ginid_solt', data=sub).fit(cov_type='cluster', cov_kwds={'groups': sub['iso_country']})
    save_result('jobs','migstock_wb','OLS_cross2016_full','indiv+gdp+unemp+gini',
                m.params['migstock_wb'], m.bse['migstock_wb'], m.pvalues['migstock_wb'],
                m.nobs, sub['iso_country'].nunique(), 1,
                '2016 cross-section, jobs, full macro controls')
except Exception as e: print(f"M7 failed: {e}"); model_id += 1

# M8: 2016 cross-section, welfare_index, with ethnic frac
sub = df[df['year']==2016].dropna(subset=['welfare_index','migstock_wb','age','educ','female','employed','log_gdp','wdi_unempilo','al_ethnic'])
try:
    m = smf.ols('welfare_index ~ migstock_wb + al_ethnic + age + educ + female + employed + log_gdp + wdi_unempilo', data=sub).fit(cov_type='cluster', cov_kwds={'groups': sub['iso_country']})
    save_result('welfare_index','migstock_wb','OLS_cross2016_ethnic','indiv+gdp+unemp+ethnic',
                m.params['migstock_wb'], m.bse['migstock_wb'], m.pvalues['migstock_wb'],
                m.nobs, sub['iso_country'].nunique(), 1,
                '2016 cross-section + ethnic fractionalization')
except Exception as e: print(f"M8 failed: {e}"); model_id += 1

# M9: Pooled all waves, welfare_index, migstock_wb, full kitchen-sink, country+wave FE
sub = df.dropna(subset=['welfare_index','migstock_wb','age','educ','female','employed','log_gdp','wdi_unempilo','ginid_solt','al_ethnic'])
try:
    m = smf.ols('welfare_index ~ migstock_wb + al_ethnic + age + educ + female + employed + log_gdp + wdi_unempilo + ginid_solt + C(country_fe) + C(wave_fe)', data=sub).fit(cov_type='cluster', cov_kwds={'groups': sub['iso_country']})
    save_result('welfare_index','migstock_wb','OLS_country_wave_FE_kitchen_sink','all_indiv+all_country+country_FE+wave_FE',
                m.params['migstock_wb'], m.bse['migstock_wb'], m.pvalues['migstock_wb'],
                m.nobs, sub['iso_country'].nunique(), sub['wave'].nunique(),
                'All controls + country+wave FE (kitchen sink)')
except Exception as e: print(f"M9 failed: {e}"); model_id += 1

# M10: MixedLM, jobs, migstock_wb, country random intercept, wave FE, full individual+country controls
sub = df.dropna(subset=['jobs','migstock_wb','age','educ','female','employed','log_gdp','wdi_unempilo'])
try:
    mlm = MixedLM.from_formula(
        'jobs ~ migstock_wb + age + educ + female + employed + log_gdp + wdi_unempilo + C(wave_fe)',
        groups=sub['country_fe'], data=sub
    ).fit(reml=True, method='lbfgs')
    save_result('jobs','migstock_wb','MixedLM_country_RE_wave_FE_full','indiv+gdp+unemp+wave_FE',
                mlm.params['migstock_wb'], mlm.bse['migstock_wb'], mlm.pvalues['migstock_wb'],
                mlm.nobs, sub['iso_country'].nunique(), sub['wave'].nunique(),
                'Mixed LM country RE + wave FE, full macro controls')
except Exception as e: print(f"M10 failed: {e}"); model_id += 1

results_df = pd.DataFrame(results)
print("\nRound 7 Results:")
print(results_df[['model_id','dep_var','immigration_measure','ame','ame_se','ame_pvalue','n_obs']].to_string())
FIELDS = ["model_id","ame","ame_se","ame_pvalue","dep_var","immigration_measure","model_type","countries","waves","controls","n_obs","notes"]
results_df[FIELDS].to_csv(r'C:\AgenticBootstrap-main\examples\issp\results_retry\anti\run_01\results_r7.csv', index=False)
print("Saved results_r7.csv")
