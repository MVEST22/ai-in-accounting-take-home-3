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
for v in ['jobs', 'healthcare', 'old_age', 'unemployed', 'income_diff', 'housing']:
    df[v+'_bin'] = (df[v] >= 0.5).astype(float)
df['welfare_index'] = df[['jobs', 'healthcare', 'old_age', 'unemployed', 'income_diff', 'housing']].mean(axis=1)

results = []
model_id = 1

def save_result(dep_var, imm_var, model_type, controls, raw_coef, raw_se, raw_pval, n_obs, countries, waves, notes=''):
    global model_id
    ame = -raw_coef
    ame_se = abs(raw_se)
    ame_pval = raw_pval
    r = {'model_id': f'r2_m{model_id}', 'ame': round(ame,6), 'ame_se': round(ame_se,6),
         'ame_pvalue': round(ame_pval,6), 'dep_var': dep_var, 'immigration_measure': imm_var,
         'model_type': model_type, 'countries': countries, 'waves': waves,
         'controls': controls, 'n_obs': int(n_obs), 'notes': notes}
    results.append(r)
    print(f'r2_m{model_id}: dep={dep_var} imm={imm_var} AME={ame:.5f} SE={ame_se:.5f} p={ame_pval:.4f} n={n_obs}')
    model_id += 1

# M1: Mixed LM, jobs, migstock_wb, random intercept by country
sub = df.dropna(subset=['jobs','migstock_wb','age','educ','female','employed','log_gdp'])
try:
    mlm = MixedLM.from_formula('jobs ~ migstock_wb + age + educ + female + employed + log_gdp',
        groups=sub['country_fe'], data=sub).fit(reml=True, method='lbfgs')
    save_result('jobs','migstock_wb','MixedLM_country_RE','indiv+log_gdp',
                mlm.params['migstock_wb'],mlm.bse['migstock_wb'],mlm.pvalues['migstock_wb'],
                mlm.nobs,sub['iso_country'].nunique(),sub['wave'].nunique(),'Random intercept by country')
except Exception as e:
    print(f'M1 failed: {e}'); model_id += 1

# M2: Mixed LM, healthcare, migstock_wb, random intercept by country
sub2 = df.dropna(subset=['healthcare','migstock_wb','age','educ','female','employed','log_gdp'])
try:
    mlm2 = MixedLM.from_formula('healthcare ~ migstock_wb + age + educ + female + employed + log_gdp',
        groups=sub2['country_fe'], data=sub2).fit(reml=True, method='lbfgs')
    save_result('healthcare','migstock_wb','MixedLM_country_RE','indiv+log_gdp',
                mlm2.params['migstock_wb'],mlm2.bse['migstock_wb'],mlm2.pvalues['migstock_wb'],
                mlm2.nobs,sub2['iso_country'].nunique(),sub2['wave'].nunique(),'Random intercept by country')
except Exception as e:
    print(f'M2 failed: {e}'); model_id += 1

# M3: Mixed LM, jobs, country RE + wave FE
sub3 = df.dropna(subset=['jobs','migstock_wb','age','educ','female','employed','log_gdp','cntry_wave'])
try:
    mlm3 = MixedLM.from_formula('jobs ~ migstock_wb + age + educ + female + employed + log_gdp + C(wave_fe)',
        groups=sub3['country_fe'], data=sub3).fit(reml=True, method='lbfgs')
    save_result('jobs','migstock_wb','MixedLM_country_RE_waveFE','indiv+log_gdp+wave_FE',
                mlm3.params['migstock_wb'],mlm3.bse['migstock_wb'],mlm3.pvalues['migstock_wb'],
                mlm3.nobs,sub3['iso_country'].nunique(),sub3['wave'].nunique(),'Random intercept by country + wave FE')
except Exception as e:
    print(f'M3 failed: {e}'); model_id += 1

# M4: Logistic, jobs_bin, migstock_wb, full controls
sub4 = df.dropna(subset=['jobs_bin','migstock_wb','age','educ','female','employed','log_gdp','wdi_unempilo','ginid_solt'])
try:
    logit4 = smf.logit('jobs_bin ~ migstock_wb + age + educ + female + employed + log_gdp + wdi_unempilo + ginid_solt',
                        data=sub4).fit(cov_type='cluster',cov_kwds={'groups':sub4['iso_country']},disp=False)
    mfx4 = logit4.get_margeff()
    sf = mfx4.summary_frame()
    if 'migstock_wb' in sf.index:
        raw_coef=sf.loc['migstock_wb','dy/dx']; raw_se=sf.loc['migstock_wb','Std. Err.']; raw_pval=sf.loc['migstock_wb','Pr(>|z|)']
    else:
        raw_coef=logit4.params['migstock_wb']; raw_se=logit4.bse['migstock_wb']; raw_pval=logit4.pvalues['migstock_wb']
    save_result('jobs_bin','migstock_wb','Logit_AME','indiv+country',
                raw_coef,raw_se,raw_pval,int(logit4.nobs),sub4['iso_country'].nunique(),sub4['wave'].nunique(),'Logistic AME, jobs binary')
except Exception as e:
    print(f'M4 failed: {e}'); model_id += 1

# M5: OLS, welfare_index, migstock_wb, country FE + wave FE
sub5 = df.dropna(subset=['welfare_index','migstock_wb','age','educ','female','employed','log_gdp','wdi_unempilo'])
try:
    ols5 = smf.ols('welfare_index ~ migstock_wb + age + educ + female + employed + log_gdp + wdi_unempilo + C(country_fe) + C(wave_fe)',
                   data=sub5).fit(cov_type='cluster',cov_kwds={'groups':sub5['iso_country']})
    save_result('welfare_index','migstock_wb','OLS_country_wave_FE','indiv+gdp+unemp+country_FE+wave_FE',
                ols5.params['migstock_wb'],ols5.bse['migstock_wb'],ols5.pvalues['migstock_wb'],
                ols5.nobs,sub5['iso_country'].nunique(),sub5['wave'].nunique(),'Composite index, country+wave FE')
except Exception as e:
    print(f'M5 failed: {e}'); model_id += 1

# M6: OLS, jobs, migflow_pp, pooled + all controls
sub6 = df.dropna(subset=['jobs','migflow_pp','age','educ','female','employed','log_gdp','wdi_unempilo','ginid_solt'])
try:
    ols6 = smf.ols('jobs ~ migflow_pp + age + educ + female + employed + log_gdp + wdi_unempilo + ginid_solt',
                   data=sub6).fit(cov_type='cluster',cov_kwds={'groups':sub6['iso_country']})
    save_result('jobs','migflow_pp','OLS_pooled_full_controls','indiv+country',
                ols6.params['migflow_pp'],ols6.bse['migflow_pp'],ols6.pvalues['migflow_pp'],
                ols6.nobs,sub6['iso_country'].nunique(),sub6['wave'].nunique(),'Flow measure pp, jobs')
except Exception as e:
    print(f'M6 failed: {e}'); model_id += 1

# M7: OLS, welfare_index, migstock_wb, interaction with al_ethnic
sub7 = df.dropna(subset=['welfare_index','migstock_wb','al_ethnic','age','educ','female','employed','log_gdp'])
try:
    sub7 = sub7.copy()
    sub7['mig_x_ethnic'] = sub7['migstock_wb'] * sub7['al_ethnic']
    ols7 = smf.ols('welfare_index ~ migstock_wb + al_ethnic + mig_x_ethnic + age + educ + female + employed + log_gdp',
                   data=sub7).fit(cov_type='cluster',cov_kwds={'groups':sub7['iso_country']})
    mean_ethnic = sub7['al_ethnic'].mean()
    total_effect = ols7.params['migstock_wb'] + ols7.params['mig_x_ethnic'] * mean_ethnic
    total_se = np.sqrt(ols7.cov_params().loc['migstock_wb','migstock_wb'] +
                       mean_ethnic**2 * ols7.cov_params().loc['mig_x_ethnic','mig_x_ethnic'] +
                       2 * mean_ethnic * ols7.cov_params().loc['migstock_wb','mig_x_ethnic'])
    t_stat = total_effect / total_se
    p_val = 2 * (1 - norm.cdf(abs(t_stat)))
    save_result('welfare_index','migstock_wb','OLS_interaction_ethnic','indiv+gdp+ethnic+interaction',
                total_effect,total_se,p_val,ols7.nobs,sub7['iso_country'].nunique(),sub7['wave'].nunique(),
                'Interaction with ethnic fractionalization, at mean')
except Exception as e:
    print(f'M7 failed: {e}'); model_id += 1

# M8: Recent waves only (2006, 2016)
sub8 = df[df['year'].isin([2006,2016])].dropna(subset=['welfare_index','migstock_wb','age','educ','female','employed'])
try:
    ols8 = smf.ols('welfare_index ~ migstock_wb + age + educ + female + employed + C(country_fe) + C(wave_fe)',
                   data=sub8).fit(cov_type='cluster',cov_kwds={'groups':sub8['iso_country']})
    save_result('welfare_index','migstock_wb','OLS_country_wave_FE_recent','indiv+country_FE+wave_FE',
                ols8.params['migstock_wb'],ols8.bse['migstock_wb'],ols8.pvalues['migstock_wb'],
                ols8.nobs,sub8['iso_country'].nunique(),sub8['wave'].nunique(),'Recent waves 2006+2016 only')
except Exception as e:
    print(f'M8 failed: {e}'); model_id += 1

# M9: OLS, housing, migstock_wb, country+wave FE
sub9 = df.dropna(subset=['housing','migstock_wb','age','educ','female','employed'])
try:
    ols9 = smf.ols('housing ~ migstock_wb + age + educ + female + employed + C(country_fe) + C(wave_fe)',
                   data=sub9).fit(cov_type='cluster',cov_kwds={'groups':sub9['iso_country']})
    save_result('housing','migstock_wb','OLS_country_wave_FE','indiv+country_FE+wave_FE',
                ols9.params['migstock_wb'],ols9.bse['migstock_wb'],ols9.pvalues['migstock_wb'],
                ols9.nobs,sub9['iso_country'].nunique(),sub9['wave'].nunique(),'Housing outcome, country+wave FE')
except Exception as e:
    print(f'M9 failed: {e}'); model_id += 1

# M10: OLS, income_diff, migstock_un, country+wave FE
sub10 = df.dropna(subset=['income_diff','migstock_un','age','educ','female','employed'])
try:
    ols10 = smf.ols('income_diff ~ migstock_un + age + educ + female + employed + C(country_fe) + C(wave_fe)',
                    data=sub10).fit(cov_type='cluster',cov_kwds={'groups':sub10['iso_country']})
    save_result('income_diff','migstock_un','OLS_country_wave_FE','indiv+country_FE+wave_FE',
                ols10.params['migstock_un'],ols10.bse['migstock_un'],ols10.pvalues['migstock_un'],
                ols10.nobs,sub10['iso_country'].nunique(),sub10['wave'].nunique(),'Income diff, UN migstock, country+wave FE')
except Exception as e:
    print(f'M10 failed: {e}'); model_id += 1

results_df = pd.DataFrame(results)
print()
print('Round 2 Results:')
print(results_df[['model_id','dep_var','immigration_measure','ame','ame_se','ame_pvalue','n_obs']].to_string())
FIELDS = ['model_id','ame','ame_se','ame_pvalue','dep_var','immigration_measure','model_type','countries','waves','controls','n_obs','notes']
results_df[FIELDS].to_csv(r'C:\AgenticBootstrap-main\examples\issp\results_retry\anti\run_01\results_r2.csv', index=False)
print('Saved results_r2.csv')
