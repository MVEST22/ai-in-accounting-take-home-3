"""
Round 2: Revisions from Round 1
- Round 1 showed consistently positive AMEs (more immigration -> less welfare support)
  across all OLS models. This may reflect compositional bias (richer, low-welfare countries
  have high immigration) rather than true causal effect.
- Key revision: Use multilevel models (mixed effects) to properly account for the
  nested structure (individuals within countries).
- Try clustered SEs at country level for inference.
- Explore whether wave/time FE change results.
- Try mignet_un (net flows) as alternative exposure.
- Try restricting to recent waves (2006, 2016) where immigration is more salient.
- Use different welfare outcomes to check robustness.
"""
import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
import statsmodels.api as sm
from statsmodels.regression.mixed_linear_model import MixedLM
import warnings
warnings.filterwarnings('ignore')

DATA_PATH = r"C:\AgenticBootstrap-main\examples\issp\data\data_clean.csv"
OUT_PATH = r"C:\AgenticBootstrap-main\examples\issp\results\pro\run_01\results_r2.csv"

df = pd.read_csv(DATA_PATH, low_memory=False)
df['socx_oecd'] = pd.to_numeric(df['socx_oecd'], errors='coerce')

welfare_vars = ['jobs', 'healthcare', 'old_age', 'unemployed', 'income_diff', 'housing']
df['welfare_index'] = df[welfare_vars].mean(axis=1)
df['iso_country_str'] = df['iso_country'].astype(str)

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
# MODEL 1: OLS with clustered SEs at country level - welfare_index ~ migstock
# ============================================================
df1 = df[['welfare_index', 'migstock', 'age', 'educ', 'female', 'employed',
           'log_gdp', 'ginid_solt', 'wdi_unempilo', 'iso_country_str']].dropna()
mod1 = smf.ols('welfare_index ~ migstock + age + educ + female + employed + log_gdp + ginid_solt + wdi_unempilo',
               data=df1).fit(cov_type='cluster', cov_kwds={'groups': df1['iso_country_str']})
coef = mod1.params['migstock']
se = mod1.bse['migstock']
pval = mod1.pvalues['migstock']
results.append(make_result('r2_m1', -coef, se, pval, 'welfare_index', 'migstock',
                            'OLS_clustered_SE', 'all', 'all',
                            'age,educ,female,employed,log_gdp,ginid_solt,wdi_unempilo',
                            int(mod1.nobs), 'OLS clustered SEs at country level'))

# ============================================================
# MODEL 2: OLS with clustered SEs - healthcare ~ migstock
# ============================================================
df2 = df[['healthcare', 'migstock', 'age', 'educ', 'female', 'employed',
           'log_gdp', 'ginid_solt', 'wdi_unempilo', 'iso_country_str']].dropna()
mod2 = smf.ols('healthcare ~ migstock + age + educ + female + employed + log_gdp + ginid_solt + wdi_unempilo',
               data=df2).fit(cov_type='cluster', cov_kwds={'groups': df2['iso_country_str']})
coef = mod2.params['migstock']
se = mod2.bse['migstock']
pval = mod2.pvalues['migstock']
results.append(make_result('r2_m2', -coef, se, pval, 'healthcare', 'migstock',
                            'OLS_clustered_SE', 'all', 'all',
                            'age,educ,female,employed,log_gdp,ginid_solt,wdi_unempilo',
                            int(mod2.nobs), 'OLS clustered SEs at country level'))

# ============================================================
# MODEL 3: Multilevel model (random intercepts by country) - welfare_index
# ============================================================
df3 = df[['welfare_index', 'migstock', 'age', 'educ', 'female', 'employed',
           'log_gdp', 'ginid_solt', 'iso_country_str']].dropna()
# MixedLM with random intercepts
mod3 = MixedLM.from_formula(
    'welfare_index ~ migstock + age + educ + female + employed + log_gdp + ginid_solt',
    groups='iso_country_str',
    data=df3
).fit(reml=True, method='lbfgs')
coef = mod3.params['migstock']
se = mod3.bse['migstock']
pval = mod3.pvalues['migstock']
results.append(make_result('r2_m3', -coef, se, pval, 'welfare_index', 'migstock',
                            'MixedLM_random_intercept', 'all', 'all',
                            'age,educ,female,employed,log_gdp,ginid_solt',
                            int(df3.shape[0]), 'Mixed LM random intercepts by country'))

# ============================================================
# MODEL 4: OLS country+wave FE with clustered SEs - welfare_index
# ============================================================
df4 = df[['welfare_index', 'migstock', 'age', 'educ', 'female', 'employed',
           'log_gdp', 'iso_country_str', 'wave']].dropna()
mod4 = smf.ols('welfare_index ~ migstock + age + educ + female + employed + log_gdp + C(iso_country_str) + C(wave)',
               data=df4).fit(cov_type='cluster', cov_kwds={'groups': df4['iso_country_str']})
coef = mod4.params['migstock']
se = mod4.bse['migstock']
pval = mod4.pvalues['migstock']
results.append(make_result('r2_m4', -coef, se, pval, 'welfare_index', 'migstock',
                            'OLS_country_wave_FE_clustered', 'all', 'all',
                            'age,educ,female,employed,log_gdp,country_FE,wave_FE',
                            int(mod4.nobs), 'Country+wave FE, clustered SEs'))

# ============================================================
# MODEL 5: Recent waves only (2006, 2016) - welfare_index ~ migstock
# ============================================================
df5 = df[df['year'] >= 2006][['welfare_index', 'migstock', 'age', 'educ', 'female', 'employed',
                                'log_gdp', 'ginid_solt', 'wdi_unempilo', 'iso_country_str']].dropna()
mod5 = smf.ols('welfare_index ~ migstock + age + educ + female + employed + log_gdp + ginid_solt + wdi_unempilo',
               data=df5).fit(cov_type='cluster', cov_kwds={'groups': df5['iso_country_str']})
coef = mod5.params['migstock']
se = mod5.bse['migstock']
pval = mod5.pvalues['migstock']
results.append(make_result('r2_m5', -coef, se, pval, 'welfare_index', 'migstock',
                            'OLS_clustered_recent_waves', 'all', '2006,2016',
                            'age,educ,female,employed,log_gdp,ginid_solt,wdi_unempilo',
                            int(mod5.nobs), 'Restricted to recent waves (2006+)'))

# ============================================================
# MODEL 6: Net migration (mignet_un) - welfare_index
# ============================================================
df6 = df[['welfare_index', 'mignet_un', 'age', 'educ', 'female', 'employed',
           'log_gdp', 'ginid_solt', 'wdi_unempilo', 'iso_country_str']].dropna()
mod6 = smf.ols('welfare_index ~ mignet_un + age + educ + female + employed + log_gdp + ginid_solt + wdi_unempilo',
               data=df6).fit(cov_type='cluster', cov_kwds={'groups': df6['iso_country_str']})
coef = mod6.params['mignet_un']
se = mod6.bse['mignet_un']
pval = mod6.pvalues['mignet_un']
results.append(make_result('r2_m6', -coef, se, pval, 'welfare_index', 'mignet_un',
                            'OLS_clustered_SE', 'all', 'all',
                            'age,educ,female,employed,log_gdp,ginid_solt,wdi_unempilo',
                            int(mod6.nobs), 'Net migration (UN), clustered SEs'))

# ============================================================
# MODEL 7: OLS with socx_oecd as control - welfare_index
# ============================================================
df7 = df[['welfare_index', 'migstock', 'age', 'educ', 'female', 'employed',
           'log_gdp', 'ginid_solt', 'wdi_unempilo', 'socx_oecd', 'iso_country_str']].dropna()
mod7 = smf.ols('welfare_index ~ migstock + age + educ + female + employed + log_gdp + ginid_solt + wdi_unempilo + socx_oecd',
               data=df7).fit(cov_type='cluster', cov_kwds={'groups': df7['iso_country_str']})
coef = mod7.params['migstock']
se = mod7.bse['migstock']
pval = mod7.pvalues['migstock']
results.append(make_result('r2_m7', -coef, se, pval, 'welfare_index', 'migstock',
                            'OLS_clustered_with_socx', 'all', 'all',
                            'age,educ,female,employed,log_gdp,ginid_solt,wdi_unempilo,socx_oecd',
                            int(mod7.nobs), 'Added social expenditure as control'))

# ============================================================
# MODEL 8: housing ~ migstock with country FE clustered
# ============================================================
df8 = df[['housing', 'migstock', 'age', 'educ', 'female', 'employed',
           'log_gdp', 'ginid_solt', 'iso_country_str', 'wave']].dropna()
mod8 = smf.ols('housing ~ migstock + age + educ + female + employed + log_gdp + ginid_solt + C(iso_country_str) + C(wave)',
               data=df8).fit(cov_type='cluster', cov_kwds={'groups': df8['iso_country_str']})
coef = mod8.params['migstock']
se = mod8.bse['migstock']
pval = mod8.pvalues['migstock']
results.append(make_result('r2_m8', -coef, se, pval, 'housing', 'migstock',
                            'OLS_country_wave_FE_clustered', 'all', 'all',
                            'age,educ,female,employed,log_gdp,ginid_solt,country_FE,wave_FE',
                            int(mod8.nobs), 'Housing support, country+wave FE'))

# ============================================================
# MODEL 9: Western Europe subset - welfare_index
# Western Europe (approximate iso codes): DE=276, AT=40, CH=756, NL=528, NO=578, SE=752, DK=208
# FR=250, GB=826, FI=246, BE=56, IE=372, ES=724, IT=380, PT=620
# ============================================================
western_europe = [276, 40, 756, 528, 578, 752, 208, 250, 826, 246, 56, 372, 724, 380, 620]
df9 = df[df['iso_country'].isin(western_europe)][
    ['welfare_index', 'migstock', 'age', 'educ', 'female', 'employed',
     'log_gdp', 'ginid_solt', 'wdi_unempilo', 'iso_country_str']].dropna()
mod9 = smf.ols('welfare_index ~ migstock + age + educ + female + employed + log_gdp + ginid_solt + wdi_unempilo',
               data=df9).fit(cov_type='cluster', cov_kwds={'groups': df9['iso_country_str']})
coef = mod9.params['migstock']
se = mod9.bse['migstock']
pval = mod9.pvalues['migstock']
results.append(make_result('r2_m9', -coef, se, pval, 'welfare_index', 'migstock',
                            'OLS_clustered_western_europe', 'western_europe', 'all',
                            'age,educ,female,employed,log_gdp,ginid_solt,wdi_unempilo',
                            int(mod9.nobs), 'Western Europe only subset'))

# ============================================================
# MODEL 10: OLS - old_age ~ migstock + country FE + wave FE clustered
# ============================================================
df10 = df[['old_age', 'migstock', 'age', 'educ', 'female', 'employed',
            'log_gdp', 'iso_country_str', 'wave']].dropna()
mod10 = smf.ols('old_age ~ migstock + age + educ + female + employed + log_gdp + C(iso_country_str) + C(wave)',
                data=df10).fit(cov_type='cluster', cov_kwds={'groups': df10['iso_country_str']})
coef = mod10.params['migstock']
se = mod10.bse['migstock']
pval = mod10.pvalues['migstock']
results.append(make_result('r2_m10', -coef, se, pval, 'old_age', 'migstock',
                            'OLS_country_wave_FE_clustered', 'all', 'all',
                            'age,educ,female,employed,log_gdp,country_FE,wave_FE',
                            int(mod10.nobs), 'Old age support, country+wave FE'))

out_df = pd.DataFrame(results)
out_df.to_csv(OUT_PATH, index=False)
print("Round 2 results saved.")
print(out_df[['model_id', 'dep_var', 'immigration_measure', 'ame', 'ame_se', 'ame_pvalue']].to_string())
