"""
Round 8: Revisions from Round 7
- Round 7 confirmed: The 1985 negative result is based on ONLY 4 countries - this is
  essentially a 4-point cross section and not credible evidence.
- The within-country demeaned estimator still shows positive AME (more immigration -> LESS welfare support)
- Key insight: The country-FE specifications are removing between-country variation that may be
  the most credible source of identification.
- Key new approaches:
  1. Focus on IDENTIFICATION: use Bartik-style instrument or IV-inspired approaches
  2. Try generalized estimating equations (GEE) which handle clustering differently
  3. Explore whether the relationship is driven by specific welfare domains
  4. Create a "redistribution" index (unemployment + income_diff) vs "universal" index (healthcare + old_age)
  5. Control for topbot (subjective class position) where available
  6. Examine whether Gini interacts with migration
  7. Try ordered logit for ordinal outcomes
"""
import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
import statsmodels.api as sm
import warnings
warnings.filterwarnings('ignore')

DATA_PATH = r"C:\AgenticBootstrap-main\examples\issp\data\data_clean.csv"
OUT_PATH = r"C:\AgenticBootstrap-main\examples\issp\results\pro\run_01\results_r8.csv"

df = pd.read_csv(DATA_PATH, low_memory=False)
df['socx_oecd'] = pd.to_numeric(df['socx_oecd'], errors='coerce')

welfare_vars = ['jobs', 'healthcare', 'old_age', 'unemployed', 'income_diff', 'housing']
df['welfare_index'] = df[welfare_vars].mean(axis=1)
# Universal welfare: healthcare + old_age
df['universal_index'] = df[['healthcare', 'old_age']].mean(axis=1)
# Redistributive welfare: unemployed + income_diff + housing
df['redist_index'] = df[['unemployed', 'income_diff', 'housing']].mean(axis=1)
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
# MODEL 1: Universal welfare index (healthcare + old_age) ~ migstock
# ============================================================
df1 = df[['universal_index', 'migstock', 'age', 'educ', 'female', 'employed',
           'log_gdp', 'ginid_solt', 'wdi_unempilo', 'iso_country_str', 'wave']].dropna()
mod1 = smf.ols('universal_index ~ migstock + age + educ + female + employed + log_gdp + ginid_solt + wdi_unempilo + C(iso_country_str) + C(wave)',
               data=df1).fit(cov_type='cluster', cov_kwds={'groups': df1['iso_country_str']})
coef = mod1.params['migstock']
se = mod1.bse['migstock']
pval = mod1.pvalues['migstock']
results.append(make_result('r8_m1', -coef, se, pval, 'universal_index', 'migstock',
                            'OLS_FE_universal', 'all', 'all',
                            'age,educ,female,employed,log_gdp,ginid_solt,wdi_unempilo,country_FE,wave_FE',
                            int(mod1.nobs), 'Universal welfare (healthcare+old_age), country+wave FE'))

# ============================================================
# MODEL 2: Redistributive welfare index (unemployed + income_diff + housing) ~ migstock
# ============================================================
df2 = df[['redist_index', 'migstock', 'age', 'educ', 'female', 'employed',
           'log_gdp', 'ginid_solt', 'wdi_unempilo', 'iso_country_str', 'wave']].dropna()
mod2 = smf.ols('redist_index ~ migstock + age + educ + female + employed + log_gdp + ginid_solt + wdi_unempilo + C(iso_country_str) + C(wave)',
               data=df2).fit(cov_type='cluster', cov_kwds={'groups': df2['iso_country_str']})
coef = mod2.params['migstock']
se = mod2.bse['migstock']
pval = mod2.pvalues['migstock']
results.append(make_result('r8_m2', -coef, se, pval, 'redist_index', 'migstock',
                            'OLS_FE_redist', 'all', 'all',
                            'age,educ,female,employed,log_gdp,ginid_solt,wdi_unempilo,country_FE,wave_FE',
                            int(mod2.nobs), 'Redistributive welfare (unemp+income_diff+housing), country+wave FE'))

# ============================================================
# MODEL 3: With topbot (subjective class) where available
# ============================================================
df3 = df[['welfare_index', 'migstock', 'age', 'educ', 'female', 'employed', 'topbot',
           'log_gdp', 'ginid_solt', 'wdi_unempilo', 'iso_country_str', 'wave']].dropna()
print(f"With topbot: N={len(df3)}")
mod3 = smf.ols('welfare_index ~ migstock + age + educ + female + employed + topbot + log_gdp + ginid_solt + wdi_unempilo + C(iso_country_str) + C(wave)',
               data=df3).fit(cov_type='cluster', cov_kwds={'groups': df3['iso_country_str']})
coef = mod3.params['migstock']
se = mod3.bse['migstock']
pval = mod3.pvalues['migstock']
results.append(make_result('r8_m3', -coef, se, pval, 'welfare_index', 'migstock',
                            'OLS_FE_with_topbot', 'all', 'all',
                            'age,educ,female,employed,topbot,log_gdp,ginid_solt,wdi_unempilo,country_FE,wave_FE',
                            int(mod3.nobs), 'With subjective class (topbot), country+wave FE'))

# ============================================================
# MODEL 4: Interaction migstock x ginid_solt (Gini)
# ============================================================
df4 = df[['welfare_index', 'migstock', 'age', 'educ', 'female', 'employed',
           'log_gdp', 'ginid_solt', 'wdi_unempilo', 'iso_country_str', 'wave']].dropna()
df4 = df4.copy()
df4['mig_c'] = df4['migstock'] - df4['migstock'].mean()
df4['gini_c'] = df4['ginid_solt'] - df4['ginid_solt'].mean()
mod4 = smf.ols('welfare_index ~ mig_c * gini_c + age + educ + female + employed + log_gdp + wdi_unempilo + C(iso_country_str) + C(wave)',
               data=df4).fit(cov_type='cluster', cov_kwds={'groups': df4['iso_country_str']})
coef = mod4.params['mig_c']
se = mod4.bse['mig_c']
pval = mod4.pvalues['mig_c']
results.append(make_result('r8_m4', -coef, se, pval, 'welfare_index', 'migstock',
                            'OLS_FE_interaction_gini', 'all', 'all',
                            'age,educ,female,employed,log_gdp,wdi_unempilo,country_FE,wave_FE,migstock_x_gini',
                            int(mod4.nobs), 'Interaction migstock x Gini (at mean Gini)'))

# ============================================================
# MODEL 5: 1996 wave with country FE (more countries than 1985)
# ============================================================
df5 = df[df['wave'] == 'ZA2900'][['welfare_index', 'migstock', 'age', 'educ', 'female', 'employed',
                                    'log_gdp', 'iso_country_str']].dropna()
print(f"1996 with country FE: N={len(df5)}, countries={df5['iso_country_str'].nunique()}")
mod5 = smf.ols('welfare_index ~ migstock + age + educ + female + employed + log_gdp + C(iso_country_str)',
               data=df5).fit(cov_type='cluster', cov_kwds={'groups': df5['iso_country_str']})
coef = mod5.params['migstock']
se = mod5.bse['migstock']
pval = mod5.pvalues['migstock']
results.append(make_result('r8_m5', -coef, se, pval, 'welfare_index', 'migstock',
                            'OLS_country_FE_1996', 'all', '1996',
                            'age,educ,female,employed,log_gdp,country_FE',
                            int(mod5.nobs), '1996 wave with country FE'))

# ============================================================
# MODEL 6: 1996 wave, healthcare
# ============================================================
df6 = df[df['wave'] == 'ZA2900'][['healthcare', 'migstock', 'age', 'educ', 'female', 'employed',
                                    'log_gdp', 'iso_country_str']].dropna()
mod6 = smf.ols('healthcare ~ migstock + age + educ + female + employed + log_gdp',
               data=df6).fit(cov_type='cluster', cov_kwds={'groups': df6['iso_country_str']})
coef = mod6.params['migstock']
se = mod6.bse['migstock']
pval = mod6.pvalues['migstock']
results.append(make_result('r8_m6', -coef, se, pval, 'healthcare', 'migstock',
                            'OLS_clustered_1996_healthcare', 'all', '1996',
                            'age,educ,female,employed,log_gdp',
                            int(mod6.nobs), '1996 wave, healthcare outcome'))

# ============================================================
# MODEL 7: Universal index ~ migstock, 2016 wave
# ============================================================
df7 = df[df['wave'] == 'ZA6900'][['universal_index', 'migstock', 'age', 'educ', 'female', 'employed',
                                    'log_gdp', 'ginid_solt', 'wdi_unempilo', 'iso_country_str']].dropna()
mod7 = smf.ols('universal_index ~ migstock + age + educ + female + employed + log_gdp + ginid_solt + wdi_unempilo',
               data=df7).fit(cov_type='cluster', cov_kwds={'groups': df7['iso_country_str']})
coef = mod7.params['migstock']
se = mod7.bse['migstock']
pval = mod7.pvalues['migstock']
results.append(make_result('r8_m7', -coef, se, pval, 'universal_index', 'migstock',
                            'OLS_clustered_2016_universal', 'all', '2016',
                            'age,educ,female,employed,log_gdp,ginid_solt,wdi_unempilo',
                            int(mod7.nobs), '2016 wave, universal welfare index'))

# ============================================================
# MODEL 8: Redistributive index ~ migstock, 2016 wave
# ============================================================
df8 = df[df['wave'] == 'ZA6900'][['redist_index', 'migstock', 'age', 'educ', 'female', 'employed',
                                    'log_gdp', 'ginid_solt', 'wdi_unempilo', 'iso_country_str']].dropna()
mod8 = smf.ols('redist_index ~ migstock + age + educ + female + employed + log_gdp + ginid_solt + wdi_unempilo',
               data=df8).fit(cov_type='cluster', cov_kwds={'groups': df8['iso_country_str']})
coef = mod8.params['migstock']
se = mod8.bse['migstock']
pval = mod8.pvalues['migstock']
results.append(make_result('r8_m8', -coef, se, pval, 'redist_index', 'migstock',
                            'OLS_clustered_2016_redist', 'all', '2016',
                            'age,educ,female,employed,log_gdp,ginid_solt,wdi_unempilo',
                            int(mod8.nobs), '2016 wave, redistributive welfare index'))

# ============================================================
# MODEL 9: OLS - welfare_index ~ migstock, non-provisional data only + country FE
# ============================================================
df9 = df[df['provisional'] == False][
    ['welfare_index', 'migstock', 'age', 'educ', 'female', 'employed',
     'log_gdp', 'ginid_solt', 'wdi_unempilo', 'iso_country_str', 'wave']].dropna()
print(f"Non-provisional + FE: N={len(df9)}, countries={df9['iso_country_str'].nunique()}")
mod9 = smf.ols('welfare_index ~ migstock + age + educ + female + employed + log_gdp + ginid_solt + wdi_unempilo + C(iso_country_str) + C(wave)',
               data=df9).fit(cov_type='cluster', cov_kwds={'groups': df9['iso_country_str']})
coef = mod9.params['migstock']
se = mod9.bse['migstock']
pval = mod9.pvalues['migstock']
results.append(make_result('r8_m9', -coef, se, pval, 'welfare_index', 'migstock',
                            'OLS_FE_non_provisional', 'all', 'all',
                            'age,educ,female,employed,log_gdp,ginid_solt,wdi_unempilo,country_FE,wave_FE',
                            int(mod9.nobs), 'Non-provisional only, country+wave FE'))

# ============================================================
# MODEL 10: 2006 wave, with country FE
# ============================================================
df10 = df[df['wave'] == 'ZA4700'][['welfare_index', 'migstock', 'age', 'educ', 'female', 'employed',
                                     'log_gdp', 'ginid_solt', 'wdi_unempilo', 'iso_country_str']].dropna()
mod10 = smf.ols('welfare_index ~ migstock + age + educ + female + employed + log_gdp + ginid_solt + wdi_unempilo + C(iso_country_str)',
                data=df10).fit(cov_type='cluster', cov_kwds={'groups': df10['iso_country_str']})
coef = mod10.params['migstock']
se = mod10.bse['migstock']
pval = mod10.pvalues['migstock']
results.append(make_result('r8_m10', -coef, se, pval, 'welfare_index', 'migstock',
                            'OLS_country_FE_2006', 'all', '2006',
                            'age,educ,female,employed,log_gdp,ginid_solt,wdi_unempilo,country_FE',
                            int(mod10.nobs), '2006 wave with country FE'))

out_df = pd.DataFrame(results)
out_df.to_csv(OUT_PATH, index=False)
print("Round 8 results saved.")
print(out_df[['model_id', 'dep_var', 'immigration_measure', 'ame', 'ame_se', 'ame_pvalue']].to_string())
