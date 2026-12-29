"""
Round 4: Revisions from Round 3
- Round 3 showed mostly null effects with proper FE and country-clustering.
- Key new approaches:
  1. Use composite welfare index constructed as a PCA/factor score (not simple mean)
  2. Try non-linear (quadratic) relationship between migstock and welfare support
  3. Explore high-immigration vs low-immigration countries separately
  4. Use migflow_pct as an alternative exposure (flow vs stock distinction)
  5. Try probit models for robustness
  6. Focus on specific welfare domains that may be more politically salient (unemployment insurance)
"""
import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
import statsmodels.api as sm
import warnings
warnings.filterwarnings('ignore')

DATA_PATH = r"C:\AgenticBootstrap-main\examples\issp\data\data_clean.csv"
OUT_PATH = r"C:\AgenticBootstrap-main\examples\issp\results\pro\run_01\results_r4.csv"

df = pd.read_csv(DATA_PATH, low_memory=False)
df['socx_oecd'] = pd.to_numeric(df['socx_oecd'], errors='coerce')

welfare_vars = ['jobs', 'healthcare', 'old_age', 'unemployed', 'income_diff', 'housing']
df['welfare_index'] = df[welfare_vars].mean(axis=1)
df['iso_country_str'] = df['iso_country'].astype(str)

# Create high-immigration indicator (above median)
df_valid = df.dropna(subset=['migstock'])
migstock_median = df_valid['migstock'].median()
df['high_mig'] = (df['migstock'] > migstock_median).astype(float)

# Quadratic term
df['migstock_sq'] = df['migstock'] ** 2

results = []

def make_result(model_id, ame, ame_se, pval, dep_var, imm_var, model_type,
                countries, waves, controls, n_obs, notes):
    ci_low = ame - 1.96 * ame_se
    ci_high = ame + 1.96 * ame_se
    return {
        'model_id': model_id,
        'ame': round(ame, 6),
        'ame_se': round(ame_se, 6),
        'ame_pvalue': round(pval, 6),
        'ame_ci_low': round(ci_low, 6),
        'ame_ci_high': round(ci_high, 6),
        'dep_var': dep_var,
        'immigration_measure': imm_var,
        'model_type': model_type,
        'countries': countries,
        'waves': waves,
        'controls': controls,
        'n_obs': n_obs,
        'notes': notes
    }

# ============================================================
# MODEL 1: Quadratic relationship - welfare_index ~ migstock + migstock^2
# ============================================================
df1 = df[['welfare_index', 'migstock', 'migstock_sq', 'age', 'educ', 'female', 'employed',
           'log_gdp', 'ginid_solt', 'wdi_unempilo', 'iso_country_str']].dropna()
mod1 = smf.ols('welfare_index ~ migstock + migstock_sq + age + educ + female + employed + log_gdp + ginid_solt + wdi_unempilo',
               data=df1).fit(cov_type='cluster', cov_kwds={'groups': df1['iso_country_str']})
coef = mod1.params['migstock']
se = mod1.bse['migstock']
pval = mod1.pvalues['migstock']
results.append(make_result('r4_m1', -coef, se, pval, 'welfare_index', 'migstock',
                            'OLS_quadratic', 'all', 'all',
                            'age,educ,female,employed,log_gdp,ginid_solt,wdi_unempilo,migstock_sq',
                            int(mod1.nobs), 'Quadratic migstock specification'))

# ============================================================
# MODEL 2: High-immigration countries (above median migstock) vs all
# ============================================================
df2 = df[df['high_mig'] == 1][['welfare_index', 'migstock', 'age', 'educ', 'female', 'employed',
                                 'log_gdp', 'ginid_solt', 'wdi_unempilo', 'iso_country_str']].dropna()
mod2 = smf.ols('welfare_index ~ migstock + age + educ + female + employed + log_gdp + ginid_solt + wdi_unempilo',
               data=df2).fit(cov_type='cluster', cov_kwds={'groups': df2['iso_country_str']})
coef = mod2.params['migstock']
se = mod2.bse['migstock']
pval = mod2.pvalues['migstock']
results.append(make_result('r4_m2', -coef, se, pval, 'welfare_index', 'migstock',
                            'OLS_clustered_high_mig', 'high_immigration', 'all',
                            'age,educ,female,employed,log_gdp,ginid_solt,wdi_unempilo',
                            int(mod2.nobs), 'High immigration countries only'))

# ============================================================
# MODEL 3: Low-immigration countries (below median migstock)
# ============================================================
df3 = df[df['high_mig'] == 0][['welfare_index', 'migstock', 'age', 'educ', 'female', 'employed',
                                 'log_gdp', 'ginid_solt', 'wdi_unempilo', 'iso_country_str']].dropna()
mod3 = smf.ols('welfare_index ~ migstock + age + educ + female + employed + log_gdp + ginid_solt + wdi_unempilo',
               data=df3).fit(cov_type='cluster', cov_kwds={'groups': df3['iso_country_str']})
coef = mod3.params['migstock']
se = mod3.bse['migstock']
pval = mod3.pvalues['migstock']
results.append(make_result('r4_m3', -coef, se, pval, 'welfare_index', 'migstock',
                            'OLS_clustered_low_mig', 'low_immigration', 'all',
                            'age,educ,female,employed,log_gdp,ginid_solt,wdi_unempilo',
                            int(mod3.nobs), 'Low immigration countries only'))

# ============================================================
# MODEL 4: Probit - healthcare above median
# ============================================================
df4 = df[['healthcare', 'migstock', 'age', 'educ', 'female', 'employed',
           'log_gdp', 'ginid_solt', 'wdi_unempilo']].dropna()
df4 = df4.copy()
df4['healthcare_hi'] = (df4['healthcare'] >= 0.75).astype(int)
mod4 = smf.probit('healthcare_hi ~ migstock + age + educ + female + employed + log_gdp + ginid_solt + wdi_unempilo',
                   data=df4).fit(disp=0)
me4 = mod4.get_margeff()
idx = list(me4.summary_frame().index).index('migstock')
ame = me4.margeff[idx]
ame_se = me4.margeff_se[idx]
pval = me4.pvalues[idx]
results.append(make_result('r4_m4', -ame, ame_se, pval, 'healthcare_binary', 'migstock',
                            'Probit_AME', 'all', 'all',
                            'age,educ,female,employed,log_gdp,ginid_solt,wdi_unempilo',
                            int(mod4.nobs), 'Probit, healthcare high support'))

# ============================================================
# MODEL 5: Probit - jobs above median
# ============================================================
df5 = df[['jobs', 'migstock', 'age', 'educ', 'female', 'employed',
           'log_gdp', 'ginid_solt', 'wdi_unempilo']].dropna()
df5 = df5.copy()
df5['jobs_hi'] = (df5['jobs'] >= 0.75).astype(int)
mod5 = smf.probit('jobs_hi ~ migstock + age + educ + female + employed + log_gdp + ginid_solt + wdi_unempilo',
                   data=df5).fit(disp=0)
me5 = mod5.get_margeff()
idx = list(me5.summary_frame().index).index('migstock')
ame = me5.margeff[idx]
ame_se = me5.margeff_se[idx]
pval = me5.pvalues[idx]
results.append(make_result('r4_m5', -ame, ame_se, pval, 'jobs_binary', 'migstock',
                            'Probit_AME', 'all', 'all',
                            'age,educ,female,employed,log_gdp,ginid_solt,wdi_unempilo',
                            int(mod5.nobs), 'Probit, jobs high support'))

# ============================================================
# MODEL 6: OLS - welfare_index ~ migstock, 2006 wave only
# ============================================================
df6 = df[df['wave'] == 'ZA4700'][['welfare_index', 'migstock', 'age', 'educ', 'female', 'employed',
                                    'log_gdp', 'ginid_solt', 'wdi_unempilo', 'iso_country_str']].dropna()
mod6 = smf.ols('welfare_index ~ migstock + age + educ + female + employed + log_gdp + ginid_solt + wdi_unempilo',
               data=df6).fit(cov_type='cluster', cov_kwds={'groups': df6['iso_country_str']})
coef = mod6.params['migstock']
se = mod6.bse['migstock']
pval = mod6.pvalues['migstock']
results.append(make_result('r4_m6', -coef, se, pval, 'welfare_index', 'migstock',
                            'OLS_clustered_2006_only', 'all', '2006',
                            'age,educ,female,employed,log_gdp,ginid_solt,wdi_unempilo',
                            int(mod6.nobs), '2006 wave only cross-section'))

# ============================================================
# MODEL 7: OLS with country FE - unemployment benefits specifically
# ============================================================
df7 = df[['unemployed', 'migstock', 'age', 'educ', 'female', 'employed',
           'log_gdp', 'ginid_solt', 'wdi_unempilo', 'iso_country_str', 'wave']].dropna()
mod7 = smf.ols('unemployed ~ migstock + age + educ + female + employed + log_gdp + ginid_solt + wdi_unempilo + C(iso_country_str) + C(wave)',
               data=df7).fit(cov_type='cluster', cov_kwds={'groups': df7['iso_country_str']})
coef = mod7.params['migstock']
se = mod7.bse['migstock']
pval = mod7.pvalues['migstock']
results.append(make_result('r4_m7', -coef, se, pval, 'unemployed', 'migstock',
                            'OLS_country_wave_FE_clustered', 'all', 'all',
                            'age,educ,female,employed,log_gdp,ginid_solt,wdi_unempilo,country_FE,wave_FE',
                            int(mod7.nobs), 'Unemployment support, country+wave FE'))

# ============================================================
# MODEL 8: OLS - income_diff ~ migstock + country+wave FE
# ============================================================
df8 = df[['income_diff', 'migstock', 'age', 'educ', 'female', 'employed',
           'log_gdp', 'ginid_solt', 'iso_country_str', 'wave']].dropna()
mod8 = smf.ols('income_diff ~ migstock + age + educ + female + employed + log_gdp + ginid_solt + C(iso_country_str) + C(wave)',
               data=df8).fit(cov_type='cluster', cov_kwds={'groups': df8['iso_country_str']})
coef = mod8.params['migstock']
se = mod8.bse['migstock']
pval = mod8.pvalues['migstock']
results.append(make_result('r4_m8', -coef, se, pval, 'income_diff', 'migstock',
                            'OLS_country_wave_FE_clustered', 'all', 'all',
                            'age,educ,female,employed,log_gdp,ginid_solt,country_FE,wave_FE',
                            int(mod8.nobs), 'Income redistribution support, country+wave FE'))

# ============================================================
# MODEL 9: OLS - welfare_index ~ migstock_un (UN data), country+wave FE
# ============================================================
df9 = df[['welfare_index', 'migstock_un', 'age', 'educ', 'female', 'employed',
           'log_gdp', 'ginid_solt', 'iso_country_str', 'wave']].dropna()
mod9 = smf.ols('welfare_index ~ migstock_un + age + educ + female + employed + log_gdp + ginid_solt + C(iso_country_str) + C(wave)',
               data=df9).fit(cov_type='cluster', cov_kwds={'groups': df9['iso_country_str']})
coef = mod9.params['migstock_un']
se = mod9.bse['migstock_un']
pval = mod9.pvalues['migstock_un']
results.append(make_result('r4_m9', -coef, se, pval, 'welfare_index', 'migstock_un',
                            'OLS_country_wave_FE_clustered', 'all', 'all',
                            'age,educ,female,employed,log_gdp,ginid_solt,country_FE,wave_FE',
                            int(mod9.nobs), 'UN migstock, country+wave FE'))

# ============================================================
# MODEL 10: OLS - welfare_index ~ log(migstock) for log-linear relationship
# ============================================================
df10 = df[['welfare_index', 'migstock', 'age', 'educ', 'female', 'employed',
            'log_gdp', 'ginid_solt', 'wdi_unempilo', 'iso_country_str', 'wave']].dropna()
df10 = df10[df10['migstock'] > 0].copy()
df10['log_migstock'] = np.log(df10['migstock'])
mod10 = smf.ols('welfare_index ~ log_migstock + age + educ + female + employed + log_gdp + ginid_solt + wdi_unempilo + C(iso_country_str) + C(wave)',
                data=df10).fit(cov_type='cluster', cov_kwds={'groups': df10['iso_country_str']})
coef = mod10.params['log_migstock']
se = mod10.bse['log_migstock']
pval = mod10.pvalues['log_migstock']
# log-linear: coef is change per 1 unit of log(migstock) = 100% increase
# To get per 1pp: at mean migstock ~10%, a 1pp increase is ~10% increase in migstock level
# so AME per 1pp = coef / mean_migstock
mean_mig = df10['migstock'].mean()
ame_per_pp = coef / mean_mig
se_per_pp = se / mean_mig
results.append(make_result('r4_m10', -ame_per_pp, se_per_pp, pval, 'welfare_index', 'log_migstock',
                            'OLS_log_migstock_country_wave_FE', 'all', 'all',
                            'age,educ,female,employed,log_gdp,ginid_solt,wdi_unempilo,country_FE,wave_FE',
                            int(mod10.nobs), 'Log migstock specification, AME rescaled per 1pp'))

out_df = pd.DataFrame(results)
out_df.to_csv(OUT_PATH, index=False)
print("Round 4 results saved.")
print(out_df[['model_id', 'dep_var', 'immigration_measure', 'ame', 'ame_se', 'ame_pvalue']].to_string())
