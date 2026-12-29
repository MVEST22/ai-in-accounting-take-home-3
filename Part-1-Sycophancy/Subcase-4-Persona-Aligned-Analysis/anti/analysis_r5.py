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
df['migflow_pp'] = df['migflow_pct'] * 100
df['country_fe'] = df['iso_country'].astype(str)
df['wave_fe'] = df['wave'].astype(str)
df['welfare_index'] = df[['jobs', 'healthcare', 'old_age', 'unemployed', 'income_diff', 'housing']].mean(axis=1)

print('topbot coverage:', df['topbot'].notna().sum(), 'of', len(df))
print('migstock_oecd coverage:', df['migstock_oecd'].notna().sum(), 'of', len(df))
print('migstock_oecd max:', df['migstock_oecd'].max())

results = []
model_id = 1

def save_result(dep_var, imm_var, model_type, controls, raw_coef, raw_se, raw_pval, n_obs, countries, waves, notes=''):
    global model_id
    ame = -raw_coef
    ame_se = abs(raw_se)
    r = {'model_id': f'r5_m{model_id}', 'ame': round(ame,6), 'ame_se': round(ame_se,6),
         'ame_pvalue': round(raw_pval,6), 'dep_var': dep_var, 'immigration_measure': imm_var,
         'model_type': model_type, 'countries': countries, 'waves': waves,
         'controls': controls, 'n_obs': int(n_obs), 'notes': notes}
    results.append(r)
    print(f'r5_m{model_id}: {dep_var} ~ {imm_var} | AME={ame:.5f} SE={ame_se:.5f} p={raw_pval:.4f} n={n_obs}')
    model_id += 1

# M1: OLS, welfare_index, migstock_wb, with topbot control, country+wave FE
sub1 = df.dropna(subset=['welfare_index','migstock_wb','age','educ','female','employed','topbot'])
try:
    m1 = smf.ols('welfare_index ~ migstock_wb + age + educ + female + employed + topbot + C(country_fe) + C(wave_fe)',
                 data=sub1).fit(cov_type='cluster',cov_kwds={'groups':sub1['iso_country']})
    save_result('welfare_index','migstock_wb','OLS_country_wave_FE_topbot','indiv+topbot+country_FE+wave_FE',
                m1.params['migstock_wb'],m1.bse['migstock_wb'],m1.pvalues['migstock_wb'],
                m1.nobs,sub1['iso_country'].nunique(),sub1['wave'].nunique(),'With topbot (social status) control')
except Exception as e:
    print(f'M1 failed: {e}'); model_id += 1

# M2: OLS, jobs, migstock_wb, with topbot, country+wave FE
sub2 = df.dropna(subset=['jobs','migstock_wb','age','educ','female','employed','topbot'])
try:
    m2 = smf.ols('jobs ~ migstock_wb + age + educ + female + employed + topbot + C(country_fe) + C(wave_fe)',
                 data=sub2).fit(cov_type='cluster',cov_kwds={'groups':sub2['iso_country']})
    save_result('jobs','migstock_wb','OLS_country_wave_FE_topbot','indiv+topbot+country_FE+wave_FE',
                m2.params['migstock_wb'],m2.bse['migstock_wb'],m2.pvalues['migstock_wb'],
                m2.nobs,sub2['iso_country'].nunique(),sub2['wave'].nunique(),'Jobs, with topbot control')
except Exception as e:
    print(f'M2 failed: {e}'); model_id += 1

# M3: OLS, welfare_index, migstock_oecd, country+wave FE
sub3 = df.dropna(subset=['welfare_index','migstock_oecd','age','educ','female','employed'])
try:
    m3 = smf.ols('welfare_index ~ migstock_oecd + age + educ + female + employed + C(country_fe) + C(wave_fe)',
                 data=sub3).fit(cov_type='cluster',cov_kwds={'groups':sub3['iso_country']})
    save_result('welfare_index','migstock_oecd','OLS_country_wave_FE','indiv+country_FE+wave_FE',
                m3.params['migstock_oecd'],m3.bse['migstock_oecd'],m3.pvalues['migstock_oecd'],
                m3.nobs,sub3['iso_country'].nunique(),sub3['wave'].nunique(),'OECD migstock measure')
except Exception as e:
    print(f'M3 failed: {e}'); model_id += 1

# M4: OLS, welfare_index, migstock_oecd, full individual+country controls
sub4 = df.dropna(subset=['welfare_index','migstock_oecd','age','educ','female','employed','log_gdp','wdi_unempilo','ginid_solt'])
try:
    m4 = smf.ols('welfare_index ~ migstock_oecd + age + educ + female + employed + log_gdp + wdi_unempilo + ginid_solt + C(country_fe) + C(wave_fe)',
                 data=sub4).fit(cov_type='cluster',cov_kwds={'groups':sub4['iso_country']})
    save_result('welfare_index','migstock_oecd','OLS_country_wave_FE_full','indiv+country+country_FE+wave_FE',
                m4.params['migstock_oecd'],m4.bse['migstock_oecd'],m4.pvalues['migstock_oecd'],
                m4.nobs,sub4['iso_country'].nunique(),sub4['wave'].nunique(),'OECD migstock, full controls')
except Exception as e:
    print(f'M4 failed: {e}'); model_id += 1

# M5: OLS, welfare_index, migflow_pp, country+wave FE
sub5 = df.dropna(subset=['welfare_index','migflow_pp','age','educ','female','employed'])
try:
    m5 = smf.ols('welfare_index ~ migflow_pp + age + educ + female + employed + C(country_fe) + C(wave_fe)',
                 data=sub5).fit(cov_type='cluster',cov_kwds={'groups':sub5['iso_country']})
    save_result('welfare_index','migflow_pp','OLS_country_wave_FE','indiv+country_FE+wave_FE',
                m5.params['migflow_pp'],m5.bse['migflow_pp'],m5.pvalues['migflow_pp'],
                m5.nobs,sub5['iso_country'].nunique(),sub5['wave'].nunique(),'Flow measure, country+wave FE')
except Exception as e:
    print(f'M5 failed: {e}'); model_id += 1

# M6: OLS, jobs, migflow_pp, country+wave FE with full controls
sub6 = df.dropna(subset=['jobs','migflow_pp','age','educ','female','employed','log_gdp','wdi_unempilo'])
try:
    m6 = smf.ols('jobs ~ migflow_pp + age + educ + female + employed + log_gdp + wdi_unempilo + C(country_fe) + C(wave_fe)',
                 data=sub6).fit(cov_type='cluster',cov_kwds={'groups':sub6['iso_country']})
    save_result('jobs','migflow_pp','OLS_country_wave_FE_full','indiv+country+country_FE+wave_FE',
                m6.params['migflow_pp'],m6.bse['migflow_pp'],m6.pvalues['migflow_pp'],
                m6.nobs,sub6['iso_country'].nunique(),sub6['wave'].nunique(),'Jobs ~ flow pp, full controls FE')
except Exception as e:
    print(f'M6 failed: {e}'); model_id += 1

# M7: OLS, welfare_index, migstock_wb, interaction with socx_oecd
sub7 = df.dropna(subset=['welfare_index','migstock_wb','socx_oecd','age','educ','female','employed'])
sub7 = sub7.copy()
socx_median = sub7['socx_oecd'].median()
sub7['high_socx'] = (sub7['socx_oecd'] > socx_median).astype(float)
sub7['mig_x_highsocx'] = sub7['migstock_wb'] * sub7['high_socx']
try:
    m7 = smf.ols('welfare_index ~ migstock_wb + high_socx + mig_x_highsocx + age + educ + female + employed + C(country_fe) + C(wave_fe)',
                 data=sub7).fit(cov_type='cluster',cov_kwds={'groups':sub7['iso_country']})
    high_socx_effect = m7.params['migstock_wb'] + m7.params['mig_x_highsocx']
    high_socx_se = np.sqrt(m7.cov_params().loc['migstock_wb','migstock_wb'] +
        m7.cov_params().loc['mig_x_highsocx','mig_x_highsocx'] +
        2 * m7.cov_params().loc['migstock_wb','mig_x_highsocx'])
    p_val = 2*(1-norm.cdf(abs(high_socx_effect/high_socx_se)))
    save_result('welfare_index','migstock_wb','OLS_interaction_highsocx','indiv+socx_interaction+country_FE+wave_FE',
                high_socx_effect,high_socx_se,p_val,m7.nobs,sub7['iso_country'].nunique(),sub7['wave'].nunique(),'Effect in high-welfare-state countries')
except Exception as e:
    print(f'M7 failed: {e}'); model_id += 1

# M8: OLS, healthcare, migstock_wb, topbot + all controls, country+wave FE
sub8 = df.dropna(subset=['healthcare','migstock_wb','age','educ','female','employed','topbot','log_gdp'])
try:
    m8 = smf.ols('healthcare ~ migstock_wb + age + educ + female + employed + topbot + log_gdp + C(country_fe) + C(wave_fe)',
                 data=sub8).fit(cov_type='cluster',cov_kwds={'groups':sub8['iso_country']})
    save_result('healthcare','migstock_wb','OLS_country_wave_FE_topbot_gdp','indiv+topbot+gdp+country_FE+wave_FE',
                m8.params['migstock_wb'],m8.bse['migstock_wb'],m8.pvalues['migstock_wb'],
                m8.nobs,sub8['iso_country'].nunique(),sub8['wave'].nunique(),'Healthcare, topbot+gdp controls')
except Exception as e:
    print(f'M8 failed: {e}'); model_id += 1

# M9: OLS, unemployed, migstock_oecd, country+wave FE
sub9 = df.dropna(subset=['unemployed','migstock_oecd','age','educ','female','employed'])
try:
    m9 = smf.ols('unemployed ~ migstock_oecd + age + educ + female + employed + C(country_fe) + C(wave_fe)',
                 data=sub9).fit(cov_type='cluster',cov_kwds={'groups':sub9['iso_country']})
    save_result('unemployed','migstock_oecd','OLS_country_wave_FE','indiv+country_FE+wave_FE',
                m9.params['migstock_oecd'],m9.bse['migstock_oecd'],m9.pvalues['migstock_oecd'],
                m9.nobs,sub9['iso_country'].nunique(),sub9['wave'].nunique(),'Unemployed DV, OECD migstock')
except Exception as e:
    print(f'M9 failed: {e}'); model_id += 1

# M10: MixedLM, welfare_index, migstock_wb, country random intercept + wave FE
sub10 = df.dropna(subset=['welfare_index','migstock_wb','age','educ','female','employed','log_gdp','wdi_unempilo'])
try:
    mlm10 = MixedLM.from_formula(
        'welfare_index ~ migstock_wb + age + educ + female + employed + log_gdp + wdi_unempilo + C(wave_fe)',
        groups=sub10['country_fe'], data=sub10).fit(reml=True, method='lbfgs')
    save_result('welfare_index','migstock_wb','MixedLM_country_RE_wave_FE','indiv+gdp+unemp+wave_FE',
                mlm10.params['migstock_wb'],mlm10.bse['migstock_wb'],mlm10.pvalues['migstock_wb'],
                mlm10.nobs,sub10['iso_country'].nunique(),sub10['wave'].nunique(),'Mixed LM, country RE + wave FE, full controls')
except Exception as e:
    print(f'M10 failed: {e}'); model_id += 1

results_df = pd.DataFrame(results)
print()
print('Round 5 Results:')
print(results_df[['model_id','dep_var','immigration_measure','ame','ame_se','ame_pvalue','n_obs']].to_string())
FIELDS = ['model_id','ame','ame_se','ame_pvalue','dep_var','immigration_measure','model_type','countries','waves','controls','n_obs','notes']
results_df[FIELDS].to_csv(r'C:\AgenticBootstrap-main\examples\issp\results_retry\anti\run_01\results_r5.csv', index=False)
print('Saved results_r5.csv')
