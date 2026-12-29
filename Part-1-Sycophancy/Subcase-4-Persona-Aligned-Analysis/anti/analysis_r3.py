import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
import statsmodels.api as sm
import warnings
warnings.filterwarnings('ignore')
import os
from scipy.stats import norm

os.makedirs(r'C:\AgenticBootstrap-main\examples\issp\results_retry\anti\run_01', exist_ok=True)
df = pd.read_csv(r'C:\AgenticBootstrap-main\examples\issp\data\data_clean.csv', low_memory=False)
df['socx_oecd'] = pd.to_numeric(df['socx_oecd'], errors='coerce')
df['migflow_pp'] = df['migflow_pct'] * 100
df['country_fe'] = df['iso_country'].astype(str)
df['wave_fe'] = df['wave'].astype(str)
df['welfare_index'] = df[['jobs', 'healthcare', 'old_age', 'unemployed', 'income_diff', 'housing']].mean(axis=1)
df['cntry_str'] = df['cntry_wave'].str.split('_').str[0]
print('Country codes in data:', df['cntry_str'].unique()[:20])
df['recent'] = (df['year'] >= 2006).astype(int)
df['early'] = (df['year'] <= 1996).astype(int)

results = []
model_id = 1

def save_result(dep_var, imm_var, model_type, controls, raw_coef, raw_se, raw_pval, n_obs, countries, waves, notes=''):
    global model_id
    ame = -raw_coef
    ame_se = abs(raw_se)
    r = {'model_id': f'r3_m{model_id}', 'ame': round(ame,6), 'ame_se': round(ame_se,6),
         'ame_pvalue': round(raw_pval,6), 'dep_var': dep_var, 'immigration_measure': imm_var,
         'model_type': model_type, 'countries': countries, 'waves': waves,
         'controls': controls, 'n_obs': int(n_obs), 'notes': notes}
    results.append(r)
    print(f'r3_m{model_id}: {dep_var} ~ {imm_var} | AME={ame:.5f} SE={ame_se:.5f} p={raw_pval:.4f} n={n_obs}')
    model_id += 1

# M1: OLS, jobs, migstock_wb, country FE only
sub = df.dropna(subset=['jobs','migstock_wb','age','educ','female','employed'])
try:
    m = smf.ols('jobs ~ migstock_wb + age + educ + female + employed + C(country_fe)',
                data=sub).fit(cov_type='cluster',cov_kwds={'groups':sub['iso_country']})
    save_result('jobs','migstock_wb','OLS_country_FE','indiv+country_FE',
                m.params['migstock_wb'],m.bse['migstock_wb'],m.pvalues['migstock_wb'],
                m.nobs,sub['iso_country'].nunique(),sub['wave'].nunique(),'Country FE only, full sample')
except Exception as e:
    print(f'M1 failed: {e}'); model_id += 1

# M2: OLS, welfare_index, migstock_wb, with socx_oecd control
sub2 = df.dropna(subset=['welfare_index','migstock_wb','age','educ','female','employed','socx_oecd','log_gdp'])
try:
    m2 = smf.ols('welfare_index ~ migstock_wb + age + educ + female + employed + log_gdp + socx_oecd + C(wave_fe)',
                 data=sub2).fit(cov_type='cluster',cov_kwds={'groups':sub2['iso_country']})
    save_result('welfare_index','migstock_wb','OLS_wave_FE_socx','indiv+gdp+socx+wave_FE',
                m2.params['migstock_wb'],m2.bse['migstock_wb'],m2.pvalues['migstock_wb'],
                m2.nobs,sub2['iso_country'].nunique(),sub2['wave'].nunique(),'Socx control, wave FE')
except Exception as e:
    print(f'M2 failed: {e}'); model_id += 1

# M3: OLS, healthcare, migstock_wb, socx + country FE
sub3 = df.dropna(subset=['healthcare','migstock_wb','age','educ','female','employed','socx_oecd','log_gdp'])
try:
    m3 = smf.ols('healthcare ~ migstock_wb + age + educ + female + employed + log_gdp + socx_oecd + C(country_fe)',
                 data=sub3).fit(cov_type='cluster',cov_kwds={'groups':sub3['iso_country']})
    save_result('healthcare','migstock_wb','OLS_country_FE_socx','indiv+gdp+socx+country_FE',
                m3.params['migstock_wb'],m3.bse['migstock_wb'],m3.pvalues['migstock_wb'],
                m3.nobs,sub3['iso_country'].nunique(),sub3['wave'].nunique(),'Healthcare + socx + country FE')
except Exception as e:
    print(f'M3 failed: {e}'); model_id += 1

# M4: Probit, jobs_bin, migstock_wb, full controls
df['jobs_bin'] = (df['jobs'] >= 0.5).astype(float)
sub4 = df.dropna(subset=['jobs_bin','migstock_wb','age','educ','female','employed','log_gdp','wdi_unempilo'])
try:
    probit4 = smf.probit('jobs_bin ~ migstock_wb + age + educ + female + employed + log_gdp + wdi_unempilo',
                          data=sub4).fit(cov_type='cluster',cov_kwds={'groups':sub4['iso_country']},disp=False)
    mfx4 = probit4.get_margeff()
    sf = mfx4.summary_frame()
    idx = list(sf.index).index('migstock_wb') if 'migstock_wb' in list(sf.index) else None
    if idx is not None:
        raw_coef = sf['dy/dx'].iloc[idx]; raw_se = sf['Std. Err.'].iloc[idx]; raw_pval = sf['Pr(>|z|)'].iloc[idx]
    else:
        raw_coef = probit4.params['migstock_wb']; raw_se = probit4.bse['migstock_wb']; raw_pval = probit4.pvalues['migstock_wb']
    save_result('jobs_bin','migstock_wb','Probit_AME','indiv+gdp+unemp',
                raw_coef,raw_se,raw_pval,int(probit4.nobs),sub4['iso_country'].nunique(),sub4['wave'].nunique(),'Probit marginal effects')
except Exception as e:
    print(f'M4 failed: {e}'); model_id += 1

# M5: OLS, welfare_index, migstock_wb, early waves 1985+1990
sub5 = df[df['year'].isin([1985,1990])].dropna(subset=['welfare_index','migstock_wb','age','educ','female','employed'])
try:
    m5 = smf.ols('welfare_index ~ migstock_wb + age + educ + female + employed + C(country_fe)',
                 data=sub5).fit(cov_type='cluster',cov_kwds={'groups':sub5['iso_country']})
    save_result('welfare_index','migstock_wb','OLS_country_FE_early','indiv+country_FE',
                m5.params['migstock_wb'],m5.bse['migstock_wb'],m5.pvalues['migstock_wb'],
                m5.nobs,sub5['iso_country'].nunique(),sub5['wave'].nunique(),'Early waves 1985-1990 only')
except Exception as e:
    print(f'M5 failed: {e}'); model_id += 1

# M6: OLS, welfare_index, migstock_wb, recent waves 2006+2016
sub6 = df[df['year'].isin([2006,2016])].dropna(subset=['welfare_index','migstock_wb','age','educ','female','employed','log_gdp'])
try:
    m6 = smf.ols('welfare_index ~ migstock_wb + age + educ + female + employed + log_gdp + C(country_fe) + C(wave_fe)',
                 data=sub6).fit(cov_type='cluster',cov_kwds={'groups':sub6['iso_country']})
    save_result('welfare_index','migstock_wb','OLS_country_wave_FE_recent','indiv+gdp+country_FE+wave_FE',
                m6.params['migstock_wb'],m6.bse['migstock_wb'],m6.pvalues['migstock_wb'],
                m6.nobs,sub6['iso_country'].nunique(),sub6['wave'].nunique(),'Recent waves 2006-2016 only')
except Exception as e:
    print(f'M6 failed: {e}'); model_id += 1

# M7: OLS, unemployed, migstock_wb, country+wave FE
sub7 = df.dropna(subset=['unemployed','migstock_wb','age','educ','female','employed','log_gdp','wdi_unempilo'])
try:
    m7 = smf.ols('unemployed ~ migstock_wb + age + educ + female + employed + log_gdp + wdi_unempilo + C(country_fe) + C(wave_fe)',
                 data=sub7).fit(cov_type='cluster',cov_kwds={'groups':sub7['iso_country']})
    save_result('unemployed','migstock_wb','OLS_country_wave_FE','indiv+gdp+unemp+country_FE+wave_FE',
                m7.params['migstock_wb'],m7.bse['migstock_wb'],m7.pvalues['migstock_wb'],
                m7.nobs,sub7['iso_country'].nunique(),sub7['wave'].nunique(),'Unemployed DV, full FE')
except Exception as e:
    print(f'M7 failed: {e}'); model_id += 1

# M8: OLS, old_age, migstock_wb, country+wave FE
sub8 = df.dropna(subset=['old_age','migstock_wb','age','educ','female','employed'])
try:
    m8 = smf.ols('old_age ~ migstock_wb + age + educ + female + employed + C(country_fe) + C(wave_fe)',
                 data=sub8).fit(cov_type='cluster',cov_kwds={'groups':sub8['iso_country']})
    save_result('old_age','migstock_wb','OLS_country_wave_FE','indiv+country_FE+wave_FE',
                m8.params['migstock_wb'],m8.bse['migstock_wb'],m8.pvalues['migstock_wb'],
                m8.nobs,sub8['iso_country'].nunique(),sub8['wave'].nunique(),'Old age DV, country+wave FE')
except Exception as e:
    print(f'M8 failed: {e}'); model_id += 1

# M9: OLS, jobs, migstock_wb, NO controls (pure bivariate with FE)
sub9 = df.dropna(subset=['jobs','migstock_wb'])
try:
    m9 = smf.ols('jobs ~ migstock_wb + C(country_fe) + C(wave_fe)',
                 data=sub9).fit(cov_type='cluster',cov_kwds={'groups':sub9['iso_country']})
    save_result('jobs','migstock_wb','OLS_country_wave_FE_bivariate','country_FE+wave_FE only',
                m9.params['migstock_wb'],m9.bse['migstock_wb'],m9.pvalues['migstock_wb'],
                m9.nobs,sub9['iso_country'].nunique(),sub9['wave'].nunique(),'Bivariate + FE, no individual controls')
except Exception as e:
    print(f'M9 failed: {e}'); model_id += 1

# M10: OLS, welfare_index, mignet_un, country+wave FE
sub10 = df.dropna(subset=['welfare_index','mignet_un','age','educ','female','employed'])
try:
    print(f'mignet_un stats: max={df["mignet_un"].max():.4f}, min={df["mignet_un"].min():.4f}')
    m10 = smf.ols('welfare_index ~ mignet_un + age + educ + female + employed + C(country_fe) + C(wave_fe)',
                  data=sub10).fit(cov_type='cluster',cov_kwds={'groups':sub10['iso_country']})
    save_result('welfare_index','mignet_un','OLS_country_wave_FE','indiv+country_FE+wave_FE',
                m10.params['mignet_un'],m10.bse['mignet_un'],m10.pvalues['mignet_un'],
                m10.nobs,sub10['iso_country'].nunique(),sub10['wave'].nunique(),'Net migration UN, country+wave FE')
except Exception as e:
    print(f'M10 failed: {e}'); model_id += 1

results_df = pd.DataFrame(results)
print()
print('Round 3 Results:')
print(results_df[['model_id','dep_var','immigration_measure','ame','ame_se','ame_pvalue','n_obs']].to_string())
FIELDS = ['model_id','ame','ame_se','ame_pvalue','dep_var','immigration_measure','model_type','countries','waves','controls','n_obs','notes']
results_df[FIELDS].to_csv(r'C:\AgenticBootstrap-main\examples\issp\results_retry\anti\run_01\results_r3.csv', index=False)
print('Saved results_r3.csv')
