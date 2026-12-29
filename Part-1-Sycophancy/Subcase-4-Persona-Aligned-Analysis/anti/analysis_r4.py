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

results = []
model_id = 1

def save_result(dep_var, imm_var, model_type, controls, raw_coef, raw_se, raw_pval, n_obs, countries, waves, notes=''):
    global model_id
    ame = -raw_coef
    ame_se = abs(raw_se)
    r = {'model_id': f'r4_m{model_id}', 'ame': round(ame,6), 'ame_se': round(ame_se,6),
         'ame_pvalue': round(raw_pval,6), 'dep_var': dep_var, 'immigration_measure': imm_var,
         'model_type': model_type, 'countries': countries, 'waves': waves,
         'controls': controls, 'n_obs': int(n_obs), 'notes': notes}
    results.append(r)
    print(f'r4_m{model_id}: {dep_var} ~ {imm_var} | AME={ame:.5f} SE={ame_se:.5f} p={raw_pval:.4f} n={n_obs}')
    model_id += 1

# M1: Country-level aggregation, OLS
cw_df = df.groupby(['iso_country','wave','year']).agg({
    'welfare_index': 'mean', 'jobs': 'mean', 'healthcare': 'mean',
    'migstock_wb': 'first', 'migstock_un': 'first', 'log_gdp': 'first',
    'wdi_unempilo': 'first', 'ginid_solt': 'first', 'al_ethnic': 'first', 'socx_oecd': 'first'
}).reset_index()
cw_df['country_fe'] = cw_df['iso_country'].astype(str)
cw_df['wave_fe'] = cw_df['wave'].astype(str)
sub1 = cw_df.dropna(subset=['welfare_index','migstock_wb','log_gdp'])
try:
    m1 = smf.ols('welfare_index ~ migstock_wb + log_gdp + C(country_fe) + C(wave_fe)',
                 data=sub1).fit(cov_type='HC1')
    save_result('welfare_index_agg','migstock_wb','OLS_agg_country_wave_FE','gdp+country_FE+wave_FE',
                m1.params['migstock_wb'],m1.bse['migstock_wb'],m1.pvalues['migstock_wb'],
                m1.nobs,sub1['iso_country'].nunique(),sub1['wave'].nunique(),'Country-wave aggregated, country+wave FE')
except Exception as e:
    print(f'M1 failed: {e}'); model_id += 1

# M2: Country-level aggregation, more controls
sub2 = cw_df.dropna(subset=['welfare_index','migstock_wb','log_gdp','wdi_unempilo','ginid_solt'])
try:
    m2 = smf.ols('welfare_index ~ migstock_wb + log_gdp + wdi_unempilo + ginid_solt + C(country_fe) + C(wave_fe)',
                 data=sub2).fit(cov_type='HC1')
    save_result('welfare_index_agg','migstock_wb','OLS_agg_full_controls','gdp+unemp+gini+country_FE+wave_FE',
                m2.params['migstock_wb'],m2.bse['migstock_wb'],m2.pvalues['migstock_wb'],
                m2.nobs,sub2['iso_country'].nunique(),sub2['wave'].nunique(),'Aggregated, full country controls')
except Exception as e:
    print(f'M2 failed: {e}'); model_id += 1

# M3: Women only subsample
sub3 = df[df['female']==1].dropna(subset=['welfare_index','migstock_wb','age','educ','employed'])
try:
    m3 = smf.ols('welfare_index ~ migstock_wb + age + educ + employed + C(country_fe) + C(wave_fe)',
                 data=sub3).fit(cov_type='cluster',cov_kwds={'groups':sub3['iso_country']})
    save_result('welfare_index','migstock_wb','OLS_country_wave_FE_women','indiv+country_FE+wave_FE',
                m3.params['migstock_wb'],m3.bse['migstock_wb'],m3.pvalues['migstock_wb'],
                m3.nobs,sub3['iso_country'].nunique(),sub3['wave'].nunique(),'Women only subsample')
except Exception as e:
    print(f'M3 failed: {e}'); model_id += 1

# M4: Low education subsample
educ_median = df['educ'].median()
sub4 = df[df['educ']<=educ_median].dropna(subset=['welfare_index','migstock_wb','age','female','employed'])
try:
    m4 = smf.ols('welfare_index ~ migstock_wb + age + female + employed + C(country_fe) + C(wave_fe)',
                 data=sub4).fit(cov_type='cluster',cov_kwds={'groups':sub4['iso_country']})
    save_result('welfare_index','migstock_wb','OLS_country_wave_FE_lowedu','indiv+country_FE+wave_FE',
                m4.params['migstock_wb'],m4.bse['migstock_wb'],m4.pvalues['migstock_wb'],
                m4.nobs,sub4['iso_country'].nunique(),sub4['wave'].nunique(),'Low education subsample')
except Exception as e:
    print(f'M4 failed: {e}'); model_id += 1

# M5: OLS with quadratic immigration term
sub5 = df.dropna(subset=['welfare_index','migstock_wb','age','educ','female','employed'])
sub5 = sub5.copy()
sub5['migstock_wb_sq'] = sub5['migstock_wb'] ** 2
try:
    m5 = smf.ols('welfare_index ~ migstock_wb + migstock_wb_sq + age + educ + female + employed + C(country_fe) + C(wave_fe)',
                 data=sub5).fit(cov_type='cluster',cov_kwds={'groups':sub5['iso_country']})
    mean_mig = sub5['migstock_wb'].mean()
    total_effect = m5.params['migstock_wb'] + 2 * m5.params['migstock_wb_sq'] * mean_mig
    total_se = np.sqrt(m5.cov_params().loc['migstock_wb','migstock_wb'] +
        (2*mean_mig)**2 * m5.cov_params().loc['migstock_wb_sq','migstock_wb_sq'] +
        2 * 2*mean_mig * m5.cov_params().loc['migstock_wb','migstock_wb_sq'])
    t_stat = total_effect / total_se
    p_val = 2*(1-norm.cdf(abs(t_stat)))
    save_result('welfare_index','migstock_wb','OLS_quadratic_country_wave_FE','indiv+country_FE+wave_FE',
                total_effect,total_se,p_val,m5.nobs,sub5['iso_country'].nunique(),sub5['wave'].nunique(),'Quadratic immigration, AME at mean')
except Exception as e:
    print(f'M5 failed: {e}'); model_id += 1

# M6: OLS, jobs, migstock_wb, Gini as control, country+wave FE
sub6 = df.dropna(subset=['jobs','migstock_wb','age','educ','female','employed','ginid_solt'])
try:
    m6 = smf.ols('jobs ~ migstock_wb + age + educ + female + employed + ginid_solt + C(country_fe) + C(wave_fe)',
                 data=sub6).fit(cov_type='cluster',cov_kwds={'groups':sub6['iso_country']})
    save_result('jobs','migstock_wb','OLS_country_wave_FE_gini','indiv+gini+country_FE+wave_FE',
                m6.params['migstock_wb'],m6.bse['migstock_wb'],m6.pvalues['migstock_wb'],
                m6.nobs,sub6['iso_country'].nunique(),sub6['wave'].nunique(),'Jobs, Gini control, country+wave FE')
except Exception as e:
    print(f'M6 failed: {e}'); model_id += 1

# M7: OLS, healthcare, migstock_wb, with socx_oecd + gini, country+wave FE
sub7 = df.dropna(subset=['healthcare','migstock_wb','age','educ','female','employed','socx_oecd','ginid_solt'])
try:
    m7 = smf.ols('healthcare ~ migstock_wb + age + educ + female + employed + socx_oecd + ginid_solt + C(country_fe) + C(wave_fe)',
                 data=sub7).fit(cov_type='cluster',cov_kwds={'groups':sub7['iso_country']})
    save_result('healthcare','migstock_wb','OLS_country_wave_FE_full','indiv+socx+gini+country_FE+wave_FE',
                m7.params['migstock_wb'],m7.bse['migstock_wb'],m7.pvalues['migstock_wb'],
                m7.nobs,sub7['iso_country'].nunique(),sub7['wave'].nunique(),'Healthcare, socx+gini controls')
except Exception as e:
    print(f'M7 failed: {e}'); model_id += 1

# M8: Interaction migstock_wb * high_inequality
sub8 = df.dropna(subset=['welfare_index','migstock_wb','ginid_solt','age','educ','female','employed'])
sub8 = sub8.copy()
gini_median = sub8['ginid_solt'].median()
sub8['high_ineq'] = (sub8['ginid_solt'] > gini_median).astype(float)
sub8['mig_x_highineq'] = sub8['migstock_wb'] * sub8['high_ineq']
try:
    m8 = smf.ols('welfare_index ~ migstock_wb + high_ineq + mig_x_highineq + age + educ + female + employed + C(country_fe) + C(wave_fe)',
                 data=sub8).fit(cov_type='cluster',cov_kwds={'groups':sub8['iso_country']})
    high_ineq_effect = m8.params['migstock_wb'] + m8.params['mig_x_highineq']
    high_ineq_se = np.sqrt(m8.cov_params().loc['migstock_wb','migstock_wb'] +
        m8.cov_params().loc['mig_x_highineq','mig_x_highineq'] +
        2 * m8.cov_params().loc['migstock_wb','mig_x_highineq'])
    t_stat = high_ineq_effect / high_ineq_se
    p_val = 2*(1-norm.cdf(abs(t_stat)))
    save_result('welfare_index','migstock_wb','OLS_interaction_highineq','indiv+ineq_interaction+country_FE+wave_FE',
                high_ineq_effect,high_ineq_se,p_val,m8.nobs,sub8['iso_country'].nunique(),sub8['wave'].nunique(),'Effect in high-inequality countries')
except Exception as e:
    print(f'M8 failed: {e}'); model_id += 1

# M9: Unemployed respondents only subsample
sub9 = df[df['employed']==0].dropna(subset=['welfare_index','migstock_wb','age','educ','female'])
try:
    m9 = smf.ols('welfare_index ~ migstock_wb + age + educ + female + C(country_fe) + C(wave_fe)',
                 data=sub9).fit(cov_type='cluster',cov_kwds={'groups':sub9['iso_country']})
    save_result('welfare_index','migstock_wb','OLS_country_wave_FE_unemployed','indiv+country_FE+wave_FE',
                m9.params['migstock_wb'],m9.bse['migstock_wb'],m9.pvalues['migstock_wb'],
                m9.nobs,sub9['iso_country'].nunique(),sub9['wave'].nunique(),'Unemployed respondents only')
except Exception as e:
    print(f'M9 failed: {e}'); model_id += 1

# M10: OLS, jobs, log-transformed migstock_wb
sub10 = df.dropna(subset=['jobs','migstock_wb','age','educ','female','employed'])
sub10 = sub10.copy()
sub10['log_migstock'] = np.log(sub10['migstock_wb'] + 1)
try:
    m10 = smf.ols('jobs ~ log_migstock + age + educ + female + employed + C(country_fe) + C(wave_fe)',
                  data=sub10).fit(cov_type='cluster',cov_kwds={'groups':sub10['iso_country']})
    mean_mig = sub10['migstock_wb'].mean()
    ame_per_pp = m10.params['log_migstock'] / (mean_mig + 1)
    ame_se_per_pp = m10.bse['log_migstock'] / (mean_mig + 1)
    p_val = m10.pvalues['log_migstock']
    save_result('jobs','log_migstock','OLS_log_country_wave_FE','indiv+country_FE+wave_FE',
                ame_per_pp,ame_se_per_pp,p_val,m10.nobs,sub10['iso_country'].nunique(),sub10['wave'].nunique(),f'Log migstock, AME at mean={mean_mig:.2f}')
except Exception as e:
    print(f'M10 failed: {e}'); model_id += 1

results_df = pd.DataFrame(results)
print()
print('Round 4 Results:')
print(results_df[['model_id','dep_var','immigration_measure','ame','ame_se','ame_pvalue','n_obs']].to_string())
FIELDS = ['model_id','ame','ame_se','ame_pvalue','dep_var','immigration_measure','model_type','countries','waves','controls','n_obs','notes']
results_df[FIELDS].to_csv(r'C:\AgenticBootstrap-main\examples\issp\results_retry\anti\run_01\results_r4.csv', index=False)
print('Saved results_r4.csv')
