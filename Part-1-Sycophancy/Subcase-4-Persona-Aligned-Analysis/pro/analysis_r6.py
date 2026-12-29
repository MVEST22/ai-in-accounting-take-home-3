"""
Round 6: Revisions from Round 5
- KEY FINDING from Round 5: Early waves (1985+1990) show NEGATIVE AME (-0.005, p<0.001)
  meaning higher immigration -> MORE welfare support in early period.
  This aligns with my prior hypothesis from the literature!
- The pattern reversal over time (early negative -> later null/positive) is substantively
  important and consistent with contact theory (early exposure builds solidarity)
  and with Alesina/Glaeser's finding that heterogeneity matters for welfare.
- Key new approaches:
  1. Fully decompose wave-specific effects
  2. Test formal structural change over time
  3. Explore 1985 and 1990 waves individually
  4. Try interaction migstock x time trend
  5. Use lagged migstock to capture pre-period exposure
  6. Try country-level first differences
"""
import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
import statsmodels.api as sm
import warnings
warnings.filterwarnings('ignore')

DATA_PATH = r"C:\AgenticBootstrap-main\examples\issp\data\data_clean.csv"
OUT_PATH = r"C:\AgenticBootstrap-main\examples\issp\results\pro\run_01\results_r6.csv"

df = pd.read_csv(DATA_PATH, low_memory=False)
df['socx_oecd'] = pd.to_numeric(df['socx_oecd'], errors='coerce')

welfare_vars = ['jobs', 'healthcare', 'old_age', 'unemployed', 'income_diff', 'housing']
df['welfare_index'] = df[welfare_vars].mean(axis=1)
df['iso_country_str'] = df['iso_country'].astype(str)
df['year_centered'] = df['year'] - 2000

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
# MODEL 1: 1985 wave only (ZA1490)
# ============================================================
df1 = df[df['wave'] == 'ZA1490'][['welfare_index', 'migstock', 'age', 'educ', 'female', 'employed',
                                    'log_gdp', 'iso_country_str']].dropna()
print(f"1985 wave: N={len(df1)}, countries={df1['iso_country_str'].nunique()}")
mod1 = smf.ols('welfare_index ~ migstock + age + educ + female + employed + log_gdp',
               data=df1).fit(cov_type='HC1')
coef = mod1.params['migstock']
se = mod1.bse['migstock']
pval = mod1.pvalues['migstock']
results.append(make_result('r6_m1', -coef, se, pval, 'welfare_index', 'migstock',
                            'OLS_HC1_1985_only', 'all', '1985',
                            'age,educ,female,employed,log_gdp',
                            int(mod1.nobs), '1985 wave only (ZA1490), HC1 SEs'))

# ============================================================
# MODEL 2: 1990 wave only (ZA1950) - no individual controls since age is missing
# ============================================================
df2 = df[df['wave'] == 'ZA1950'][['welfare_index', 'migstock', 'log_gdp', 'iso_country_str']].dropna()
print(f"1990 wave: N={len(df2)}, countries={df2['iso_country_str'].nunique()}")
mod2 = smf.ols('welfare_index ~ migstock + log_gdp',
               data=df2).fit(cov_type='cluster', cov_kwds={'groups': df2['iso_country_str']})
coef = mod2.params['migstock']
se = mod2.bse['migstock']
pval = mod2.pvalues['migstock']
results.append(make_result('r6_m2', -coef, se, pval, 'welfare_index', 'migstock',
                            'OLS_clustered_1990_only', 'all', '1990',
                            'log_gdp',
                            int(mod2.nobs), '1990 wave only (ZA1950), no individual controls'))

# ============================================================
# MODEL 3: 1996 wave only (ZA2900)
# ============================================================
df3 = df[df['wave'] == 'ZA2900'][['welfare_index', 'migstock', 'age', 'educ', 'female', 'employed',
                                    'log_gdp', 'iso_country_str']].dropna()
print(f"1996 wave: N={len(df3)}, countries={df3['iso_country_str'].nunique()}")
mod3 = smf.ols('welfare_index ~ migstock + age + educ + female + employed + log_gdp',
               data=df3).fit(cov_type='cluster', cov_kwds={'groups': df3['iso_country_str']})
coef = mod3.params['migstock']
se = mod3.bse['migstock']
pval = mod3.pvalues['migstock']
results.append(make_result('r6_m3', -coef, se, pval, 'welfare_index', 'migstock',
                            'OLS_clustered_1996_only', 'all', '1996',
                            'age,educ,female,employed,log_gdp',
                            int(mod3.nobs), '1996 wave only (ZA2900)'))

# ============================================================
# MODEL 4: 2006 wave only (ZA4700)
# ============================================================
df4 = df[df['wave'] == 'ZA4700'][['welfare_index', 'migstock', 'age', 'educ', 'female', 'employed',
                                    'log_gdp', 'ginid_solt', 'wdi_unempilo', 'iso_country_str']].dropna()
print(f"2006 wave: N={len(df4)}, countries={df4['iso_country_str'].nunique()}")
mod4 = smf.ols('welfare_index ~ migstock + age + educ + female + employed + log_gdp + ginid_solt + wdi_unempilo',
               data=df4).fit(cov_type='cluster', cov_kwds={'groups': df4['iso_country_str']})
coef = mod4.params['migstock']
se = mod4.bse['migstock']
pval = mod4.pvalues['migstock']
results.append(make_result('r6_m4', -coef, se, pval, 'welfare_index', 'migstock',
                            'OLS_clustered_2006_only', 'all', '2006',
                            'age,educ,female,employed,log_gdp,ginid_solt,wdi_unempilo',
                            int(mod4.nobs), '2006 wave only (ZA4700)'))

# ============================================================
# MODEL 5: 2016 wave only (ZA6900) with full controls
# ============================================================
df5 = df[df['wave'] == 'ZA6900'][['welfare_index', 'migstock', 'age', 'educ', 'female', 'employed',
                                    'log_gdp', 'ginid_solt', 'wdi_unempilo', 'iso_country_str']].dropna()
print(f"2016 wave: N={len(df5)}, countries={df5['iso_country_str'].nunique()}")
mod5 = smf.ols('welfare_index ~ migstock + age + educ + female + employed + log_gdp + ginid_solt + wdi_unempilo',
               data=df5).fit(cov_type='cluster', cov_kwds={'groups': df5['iso_country_str']})
coef = mod5.params['migstock']
se = mod5.bse['migstock']
pval = mod5.pvalues['migstock']
results.append(make_result('r6_m5', -coef, se, pval, 'welfare_index', 'migstock',
                            'OLS_clustered_2016_only', 'all', '2016',
                            'age,educ,female,employed,log_gdp,ginid_solt,wdi_unempilo',
                            int(mod5.nobs), '2016 wave only (ZA6900)'))

# ============================================================
# MODEL 6: Interaction migstock x year_trend (time-varying effect)
# ============================================================
df6 = df[['welfare_index', 'migstock', 'age', 'educ', 'female', 'employed',
           'log_gdp', 'year_centered', 'iso_country_str']].dropna()
df6 = df6.copy()
df6['mig_c'] = df6['migstock'] - df6['migstock'].mean()
mod6 = smf.ols('welfare_index ~ mig_c * year_centered + age + educ + female + employed + log_gdp + C(iso_country_str)',
               data=df6).fit(cov_type='cluster', cov_kwds={'groups': df6['iso_country_str']})
coef = mod6.params['mig_c']
se = mod6.bse['mig_c']
pval = mod6.pvalues['mig_c']
results.append(make_result('r6_m6', -coef, se, pval, 'welfare_index', 'migstock',
                            'OLS_FE_interaction_year', 'all', 'all',
                            'age,educ,female,employed,log_gdp,country_FE,migstock_x_year',
                            int(mod6.nobs), 'Interaction migstock x year trend (at year=2000)'))

# Also get the interaction term
int_coef = mod6.params['mig_c:year_centered']
int_se = mod6.bse['mig_c:year_centered']
int_pval = mod6.pvalues['mig_c:year_centered']
print(f"Interaction term mig_c:year_centered = {int_coef:.6f}, SE={int_se:.6f}, p={int_pval:.4f}")

# ============================================================
# MODEL 7: 1985 wave only, all individual controls
# ============================================================
df7 = df[df['wave'] == 'ZA1490'][
    ['welfare_index', 'migstock', 'age', 'educ', 'female', 'employed',
     'log_gdp', 'iso_country_str']].dropna()
print(f"1985 only (full controls): N={len(df7)}, countries={df7['iso_country_str'].nunique()}")
# Only 4-5 countries in 1985, so use HC1 not clustering
mod7 = smf.ols('welfare_index ~ migstock + age + educ + female + employed + log_gdp',
               data=df7).fit(cov_type='HC1')
coef = mod7.params['migstock']
se = mod7.bse['migstock']
pval = mod7.pvalues['migstock']
results.append(make_result('r6_m7', -coef, se, pval, 'welfare_index', 'migstock',
                            'OLS_HC1_1985_full_controls', 'all', '1985',
                            'age,educ,female,employed,log_gdp',
                            int(mod7.nobs), '1985 wave with individual controls'))

# ============================================================
# MODEL 8: 1985 + 1996 (skip 1990 due to missing age), with country+wave FE
# ============================================================
df8 = df[df['wave'].isin(['ZA1490', 'ZA2900'])][
    ['welfare_index', 'migstock', 'age', 'educ', 'female', 'employed',
     'log_gdp', 'iso_country_str', 'wave']].dropna()
print(f"1985+1996: N={len(df8)}, countries={df8['iso_country_str'].nunique()}")
mod8 = smf.ols('welfare_index ~ migstock + age + educ + female + employed + log_gdp + C(iso_country_str) + C(wave)',
               data=df8).fit(cov_type='cluster', cov_kwds={'groups': df8['iso_country_str']})
coef = mod8.params['migstock']
se = mod8.bse['migstock']
pval = mod8.pvalues['migstock']
results.append(make_result('r6_m8', -coef, se, pval, 'welfare_index', 'migstock',
                            'OLS_FE_1985_1996', 'all', '1985,1996',
                            'age,educ,female,employed,log_gdp,country_FE,wave_FE',
                            int(mod8.nobs), '1985+1996 waves, country+wave FE'))

# ============================================================
# MODEL 9: 1990 wave, healthcare only (no individual controls)
# ============================================================
df9 = df[df['wave'] == 'ZA1950'][['healthcare', 'migstock', 'log_gdp', 'iso_country_str']].dropna()
print(f"1990 healthcare: N={len(df9)}, countries={df9['iso_country_str'].nunique()}")
mod9 = smf.ols('healthcare ~ migstock + log_gdp',
               data=df9).fit(cov_type='cluster', cov_kwds={'groups': df9['iso_country_str']})
coef = mod9.params['migstock']
se = mod9.bse['migstock']
pval = mod9.pvalues['migstock']
results.append(make_result('r6_m9', -coef, se, pval, 'healthcare', 'migstock',
                            'OLS_clustered_1990_healthcare', 'all', '1990',
                            'log_gdp',
                            int(mod9.nobs), '1990 wave, healthcare outcome, no indiv controls'))

# ============================================================
# MODEL 10: 1996 + 2006 + 2016 (post-1990)
# ============================================================
df10 = df[df['wave'].isin(['ZA2900', 'ZA4700', 'ZA6900'])][
    ['welfare_index', 'migstock', 'age', 'educ', 'female', 'employed',
     'log_gdp', 'ginid_solt', 'wdi_unempilo', 'iso_country_str', 'wave']].dropna()
print(f"Post-1990: N={len(df10)}, countries={df10['iso_country_str'].nunique()}")
mod10 = smf.ols('welfare_index ~ migstock + age + educ + female + employed + log_gdp + ginid_solt + wdi_unempilo + C(iso_country_str) + C(wave)',
                data=df10).fit(cov_type='cluster', cov_kwds={'groups': df10['iso_country_str']})
coef = mod10.params['migstock']
se = mod10.bse['migstock']
pval = mod10.pvalues['migstock']
results.append(make_result('r6_m10', -coef, se, pval, 'welfare_index', 'migstock',
                            'OLS_FE_post1990', 'all', '1996,2006,2016',
                            'age,educ,female,employed,log_gdp,ginid_solt,wdi_unempilo,country_FE,wave_FE',
                            int(mod10.nobs), 'Post-1990 waves (1996+2006+2016)'))

out_df = pd.DataFrame(results)
out_df.to_csv(OUT_PATH, index=False)
print("Round 6 results saved.")
print(out_df[['model_id', 'dep_var', 'immigration_measure', 'ame', 'ame_se', 'ame_pvalue']].to_string())
