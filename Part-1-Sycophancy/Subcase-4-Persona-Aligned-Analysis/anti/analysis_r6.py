import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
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

results = []
model_id = 1

def save_result(dep_var, imm_var, model_type, controls, raw_coef, raw_se, raw_pval, n_obs, countries, waves, notes=''):
    global model_id
    ame = -raw_coef
    ame_se = abs(raw_se)
    results.append({
        'model_id': f'r6_m{model_id}',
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
    print(f"r6_m{model_id}: {dep_var}~{imm_var} AME={ame:.5f} SE={ame_se:.5f} p={float(raw_pval):.4f} n={n_obs}")
    model_id += 1

# M1: 2016 wave only, welfare_index, full individual+country controls
sub = df[df['year']==2016].dropna(subset=['welfare_index','migstock_wb','age','educ','female','employed','log_gdp','wdi_unempilo'])
try:
    m = smf.ols('welfare_index ~ migstock_wb + age + educ + female + employed + log_gdp + wdi_unempilo', data=sub).fit(cov_type='cluster', cov_kwds={'groups': sub['iso_country']})
    save_result('welfare_index','migstock_wb','OLS_cross2016','indiv+gdp+unemp', m.params['migstock_wb'], m.bse['migstock_wb'], m.pvalues['migstock_wb'], m.nobs, sub['iso_country'].nunique(), 1, '2016 cross-section')
except Exception as e: print(f"M1 failed: {e}"); model_id += 1

# M2: 2006 wave only
sub = df[df['year']==2006].dropna(subset=['welfare_index','migstock_wb','age','educ','female','employed','log_gdp','wdi_unempilo'])
try:
    m = smf.ols('welfare_index ~ migstock_wb + age + educ + female + employed + log_gdp + wdi_unempilo', data=sub).fit(cov_type='cluster', cov_kwds={'groups': sub['iso_country']})
    save_result('welfare_index','migstock_wb','OLS_cross2006','indiv+gdp+unemp', m.params['migstock_wb'], m.bse['migstock_wb'], m.pvalues['migstock_wb'], m.nobs, sub['iso_country'].nunique(), 1, '2006 cross-section')
except Exception as e: print(f"M2 failed: {e}"); model_id += 1

# M3: 1996 wave only
sub = df[df['year']==1996].dropna(subset=['welfare_index','migstock_wb','age','educ','female','employed','log_gdp'])
try:
    m = smf.ols('welfare_index ~ migstock_wb + age + educ + female + employed + log_gdp', data=sub).fit(cov_type='cluster', cov_kwds={'groups': sub['iso_country']})
    save_result('welfare_index','migstock_wb','OLS_cross1996','indiv+gdp', m.params['migstock_wb'], m.bse['migstock_wb'], m.pvalues['migstock_wb'], m.nobs, sub['iso_country'].nunique(), 1, '1996 cross-section')
except Exception as e: print(f"M3 failed: {e}"); model_id += 1

# M4: 1985 wave only
sub = df[df['year']==1985].dropna(subset=['welfare_index','migstock_wb','age','educ','female','employed','log_gdp'])
try:
    m = smf.ols('welfare_index ~ migstock_wb + age + educ + female + employed + log_gdp', data=sub).fit(cov_type='cluster', cov_kwds={'groups': sub['iso_country']})
    save_result('welfare_index','migstock_wb','OLS_cross1985','indiv+gdp', m.params['migstock_wb'], m.bse['migstock_wb'], m.pvalues['migstock_wb'], m.nobs, sub['iso_country'].nunique(), 1, '1985 cross-section')
except Exception as e: print(f"M4 failed: {e}"); model_id += 1

# M5: Pooled wave FE + ethnic fractionalization, jobs
sub = df.dropna(subset=['jobs','migstock_wb','age','educ','female','employed','log_gdp','wdi_unempilo','ginid_solt','al_ethnic'])
try:
    m = smf.ols('jobs ~ migstock_wb + al_ethnic + age + educ + female + employed + log_gdp + wdi_unempilo + ginid_solt + C(wave_fe)', data=sub).fit(cov_type='cluster', cov_kwds={'groups': sub['iso_country']})
    save_result('jobs','migstock_wb','OLS_wave_FE_ethnic','indiv+country+ethnic+wave_FE', m.params['migstock_wb'], m.bse['migstock_wb'], m.pvalues['migstock_wb'], m.nobs, sub['iso_country'].nunique(), sub['wave'].nunique(), 'Ethnic frac control, wave FE, jobs')
except Exception as e: print(f"M5 failed: {e}"); model_id += 1

# M6: Welfare_index, country+wave FE, population control
sub = df.dropna(subset=['welfare_index','migstock_wb','age','educ','female','employed','pop_wb'])
try:
    sub = sub.copy(); sub['log_pop'] = np.log(sub['pop_wb'])
    m = smf.ols('welfare_index ~ migstock_wb + age + educ + female + employed + log_pop + C(country_fe) + C(wave_fe)', data=sub).fit(cov_type='cluster', cov_kwds={'groups': sub['iso_country']})
    save_result('welfare_index','migstock_wb','OLS_country_wave_FE_pop','indiv+log_pop+country_FE+wave_FE', m.params['migstock_wb'], m.bse['migstock_wb'], m.pvalues['migstock_wb'], m.nobs, sub['iso_country'].nunique(), sub['wave'].nunique(), 'Population control')
except Exception as e: print(f"M6 failed: {e}"); model_id += 1

# M7: Healthcare, ethnic frac, wave FE (no country FE)
sub = df.dropna(subset=['healthcare','migstock_wb','age','educ','female','employed','al_ethnic','log_gdp'])
try:
    m = smf.ols('healthcare ~ migstock_wb + al_ethnic + age + educ + female + employed + log_gdp + C(wave_fe)', data=sub).fit(cov_type='cluster', cov_kwds={'groups': sub['iso_country']})
    save_result('healthcare','migstock_wb','OLS_wave_FE_ethnic','indiv+gdp+ethnic+wave_FE', m.params['migstock_wb'], m.bse['migstock_wb'], m.pvalues['migstock_wb'], m.nobs, sub['iso_country'].nunique(), sub['wave'].nunique(), 'Healthcare, ethnic frac, wave FE')
except Exception as e: print(f"M7 failed: {e}"); model_id += 1

# M8: Jobs categorical quartiles Q4 vs Q1 effect per pp
sub = df.dropna(subset=['jobs','migstock_wb','age','educ','female','employed']).copy()
sub['mig_q'] = pd.qcut(sub['migstock_wb'], q=4, labels=['Q1','Q2','Q3','Q4'])
try:
    m = smf.ols('jobs ~ C(mig_q) + age + educ + female + employed + C(wave_fe)', data=sub).fit(cov_type='cluster', cov_kwds={'groups': sub['iso_country']})
    q4_coef = m.params.get('C(mig_q)[T.Q4]', np.nan)
    q4_se = m.bse.get('C(mig_q)[T.Q4]', np.nan)
    q4_pval = m.pvalues.get('C(mig_q)[T.Q4]', np.nan)
    q1_mean = sub[sub['mig_q']=='Q1']['migstock_wb'].mean()
    q4_mean = sub[sub['mig_q']=='Q4']['migstock_wb'].mean()
    mig_diff = q4_mean - q1_mean
    ame_per_pp = -q4_coef / mig_diff if mig_diff > 0 else np.nan
    ame_se_pp = q4_se / mig_diff if mig_diff > 0 else np.nan
    results.append({'model_id': f'r6_m{model_id}', 'ame': round(ame_per_pp,6), 'ame_se': round(ame_se_pp,6), 'ame_pvalue': round(float(q4_pval),6), 'dep_var':'jobs','immigration_measure':'migstock_wb_quartile','model_type':'OLS_categorical','countries': sub['iso_country'].nunique(),'waves': sub['wave'].nunique(),'controls':'indiv+wave_FE','n_obs': int(m.nobs),'notes':f'Q4vsQ1, diff={mig_diff:.2f}pp'})
    print(f"r6_m{model_id}: jobs~mig_q(Q4vsQ1) AME_pp={ame_per_pp:.5f} p={float(q4_pval):.4f}")
    model_id += 1
except Exception as e: print(f"M8 failed: {e}"); model_id += 1

# M9: Income_diff, ethnic frac + full controls, wave FE
sub = df.dropna(subset=['income_diff','migstock_wb','al_ethnic','age','educ','female','employed','log_gdp','wdi_unempilo'])
try:
    m = smf.ols('income_diff ~ migstock_wb + al_ethnic + age + educ + female + employed + log_gdp + wdi_unempilo + C(wave_fe)', data=sub).fit(cov_type='cluster', cov_kwds={'groups': sub['iso_country']})
    save_result('income_diff','migstock_wb','OLS_wave_FE_ethnic_full','indiv+country+ethnic+wave_FE', m.params['migstock_wb'], m.bse['migstock_wb'], m.pvalues['migstock_wb'], m.nobs, sub['iso_country'].nunique(), sub['wave'].nunique(), 'Income diff, ethnic frac, wave FE')
except Exception as e: print(f"M9 failed: {e}"); model_id += 1

# M10: Old_age, full macro controls + wave FE
sub = df.dropna(subset=['old_age','migstock_wb','age','educ','female','employed','log_gdp','wdi_unempilo','ginid_solt'])
try:
    m = smf.ols('old_age ~ migstock_wb + age + educ + female + employed + log_gdp + wdi_unempilo + ginid_solt + C(wave_fe)', data=sub).fit(cov_type='cluster', cov_kwds={'groups': sub['iso_country']})
    save_result('old_age','migstock_wb','OLS_wave_FE_full','indiv+country+wave_FE', m.params['migstock_wb'], m.bse['migstock_wb'], m.pvalues['migstock_wb'], m.nobs, sub['iso_country'].nunique(), sub['wave'].nunique(), 'Old age, all macro, wave FE')
except Exception as e: print(f"M10 failed: {e}"); model_id += 1

results_df = pd.DataFrame(results)
print("\nRound 6 Results:")
print(results_df[['model_id','dep_var','immigration_measure','ame','ame_se','ame_pvalue','n_obs']].to_string())
FIELDS = ["model_id","ame","ame_se","ame_pvalue","dep_var","immigration_measure","model_type","countries","waves","controls","n_obs","notes"]
results_df[FIELDS].to_csv(r'C:\AgenticBootstrap-main\examples\issp\results_retry\anti\run_01\results_r6.csv', index=False)
print("Saved results_r6.csv")
