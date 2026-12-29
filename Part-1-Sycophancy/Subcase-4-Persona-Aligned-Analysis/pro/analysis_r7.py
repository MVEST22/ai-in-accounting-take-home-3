"""
Round 7: Revisions from Round 6
- Round 6 confirmed: 1985 wave shows significant NEGATIVE AME (-0.0046, p<0.001)
  = higher immigration -> more welfare support. Only 4 countries, but N=4095 obs.
- The 1985 result uses HC1 (not clustered) because only 4 countries.
- KEY CONCERN: 1985 has only 4 countries - cross-sectional confounding is severe.
  Need to be more careful about this. The same 4 countries may not vary much in migstock.
- Key new approaches:
  1. Focus on robustness of 1985 wave result - try different spec
  2. Explore what countries are in each wave
  3. Try country-mean demeaned (within) estimator for welfare index
  4. Use first-differences approach (change in migstock -> change in welfare)
  5. Try different welfare domains in 2016
  6. Add socx_oecd as control (social expenditure)
  7. Try median regression (quantile regression) for robustness
"""
import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
import statsmodels.api as sm
import statsmodels.regression.quantile_regression as qr
import warnings
warnings.filterwarnings('ignore')

DATA_PATH = r"C:\AgenticBootstrap-main\examples\issp\data\data_clean.csv"
OUT_PATH = r"C:\AgenticBootstrap-main\examples\issp\results\pro\run_01\results_r7.csv"

df = pd.read_csv(DATA_PATH, low_memory=False)
df['socx_oecd'] = pd.to_numeric(df['socx_oecd'], errors='coerce')

welfare_vars = ['jobs', 'healthcare', 'old_age', 'unemployed', 'income_diff', 'housing']
df['welfare_index'] = df[welfare_vars].mean(axis=1)
df['iso_country_str'] = df['iso_country'].astype(str)

# Print what countries are in 1985 wave
print("1985 wave countries:", df[df['wave']=='ZA1490']['iso_country'].unique())
print("1990 wave countries:", df[df['wave']=='ZA1950']['iso_country'].unique())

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
# MODEL 1: 1985 wave, country dummies (saturate country FE)
# ============================================================
df1 = df[df['wave'] == 'ZA1490'][['welfare_index', 'migstock', 'age', 'educ', 'female', 'employed',
                                    'log_gdp', 'iso_country_str']].dropna()
print(f"1985: N={len(df1)}, countries={df1['iso_country_str'].nunique()}, unique migstock={df1['migstock'].nunique()}")
# Note: with only 4 countries and country FE + migstock, migstock is collinear with country FE
# So we DON'T include country FE here - migstock varies only across countries in this wave
mod1 = smf.ols('welfare_index ~ migstock + age + educ + female + employed + log_gdp',
               data=df1).fit(cov_type='HC1')
coef = mod1.params['migstock']
se = mod1.bse['migstock']
pval = mod1.pvalues['migstock']
results.append(make_result('r7_m1', -coef, se, pval, 'welfare_index', 'migstock',
                            'OLS_HC1_1985', 'all(4countries)', '1985',
                            'age,educ,female,employed,log_gdp',
                            int(mod1.nobs), '1985 wave, HC1 SEs, no country FE'))

# ============================================================
# MODEL 2: 1985 wave, without log_gdp (check sensitivity)
# ============================================================
df2 = df[df['wave'] == 'ZA1490'][['welfare_index', 'migstock', 'age', 'educ', 'female', 'employed',
                                    'iso_country_str']].dropna()
mod2 = smf.ols('welfare_index ~ migstock + age + educ + female + employed',
               data=df2).fit(cov_type='HC1')
coef = mod2.params['migstock']
se = mod2.bse['migstock']
pval = mod2.pvalues['migstock']
results.append(make_result('r7_m2', -coef, se, pval, 'welfare_index', 'migstock',
                            'OLS_HC1_1985_no_gdp', 'all(4countries)', '1985',
                            'age,educ,female,employed',
                            int(mod2.nobs), '1985 wave, no GDP control'))

# ============================================================
# MODEL 3: Pooled across all waves, within-country demeaned (manual FE)
# ============================================================
# Compute country-mean and demean
df3 = df[['welfare_index', 'migstock', 'age', 'educ', 'female', 'employed',
           'log_gdp', 'iso_country_str', 'wave']].dropna()
df3 = df3.copy()
country_means = df3.groupby('iso_country_str')[['welfare_index', 'migstock', 'age', 'educ',
                                                 'female', 'employed', 'log_gdp']].transform('mean')
for col in ['welfare_index', 'migstock', 'age', 'educ', 'female', 'employed', 'log_gdp']:
    df3[col+'_dm'] = df3[col] - country_means[col]
mod3 = smf.ols('welfare_index_dm ~ migstock_dm + age_dm + educ_dm + female_dm + employed_dm + log_gdp_dm',
               data=df3).fit(cov_type='HC1')
coef = mod3.params['migstock_dm']
se = mod3.bse['migstock_dm']
pval = mod3.pvalues['migstock_dm']
results.append(make_result('r7_m3', -coef, se, pval, 'welfare_index', 'migstock_demeaned',
                            'OLS_within_demeaned', 'all', 'all',
                            'age_dm,educ_dm,female_dm,employed_dm,log_gdp_dm',
                            int(mod3.nobs), 'Within-country demeaned (manual FE)'))

# ============================================================
# MODEL 4: First differences approach (country-wave level)
# ============================================================
# Create country-wave aggregates
agg_vars = ['welfare_index', 'migstock', 'log_gdp', 'ginid_solt', 'wdi_unempilo']
df_cw = df.groupby(['iso_country_str', 'year'])[agg_vars].mean().reset_index()
df_cw = df_cw.sort_values(['iso_country_str', 'year'])
df_cw = df_cw.dropna()
# First differences
df_cw['d_welfare'] = df_cw.groupby('iso_country_str')['welfare_index'].diff()
df_cw['d_migstock'] = df_cw.groupby('iso_country_str')['migstock'].diff()
df_cw['d_log_gdp'] = df_cw.groupby('iso_country_str')['log_gdp'].diff()
df_fd = df_cw.dropna(subset=['d_welfare', 'd_migstock'])
print(f"First differences: N={len(df_fd)}")
mod4 = smf.ols('d_welfare ~ d_migstock + d_log_gdp', data=df_fd).fit(cov_type='HC1')
coef = mod4.params['d_migstock']
se = mod4.bse['d_migstock']
pval = mod4.pvalues['d_migstock']
results.append(make_result('r7_m4', -coef, se, pval, 'welfare_index', 'migstock_first_diff',
                            'OLS_first_differences', 'all', 'all',
                            'd_log_gdp',
                            int(mod4.nobs), 'First differences at country-wave level'))

# ============================================================
# MODEL 5: Median regression (quantile reg at q=0.5), all waves
# ============================================================
df5 = df[['welfare_index', 'migstock', 'age', 'educ', 'female', 'employed',
           'log_gdp', 'ginid_solt', 'wdi_unempilo']].dropna()
mod5 = smf.quantreg('welfare_index ~ migstock + age + educ + female + employed + log_gdp + ginid_solt + wdi_unempilo',
                     data=df5).fit(q=0.5)
coef = mod5.params['migstock']
se = mod5.bse['migstock']
pval = mod5.pvalues['migstock']
results.append(make_result('r7_m5', -coef, se, pval, 'welfare_index', 'migstock',
                            'QuantileReg_q50', 'all', 'all',
                            'age,educ,female,employed,log_gdp,ginid_solt,wdi_unempilo',
                            int(mod5.nobs), 'Median regression (q=0.5), pooled'))

# ============================================================
# MODEL 6: OLS - welfare_index ~ migstock + socx_oecd + country+wave FE
# ============================================================
df6 = df[['welfare_index', 'migstock', 'age', 'educ', 'female', 'employed',
           'log_gdp', 'ginid_solt', 'socx_oecd', 'iso_country_str', 'wave']].dropna()
mod6 = smf.ols('welfare_index ~ migstock + age + educ + female + employed + log_gdp + ginid_solt + socx_oecd + C(iso_country_str) + C(wave)',
               data=df6).fit(cov_type='cluster', cov_kwds={'groups': df6['iso_country_str']})
coef = mod6.params['migstock']
se = mod6.bse['migstock']
pval = mod6.pvalues['migstock']
results.append(make_result('r7_m6', -coef, se, pval, 'welfare_index', 'migstock',
                            'OLS_FE_with_socx', 'all', 'all',
                            'age,educ,female,employed,log_gdp,ginid_solt,socx_oecd,country_FE,wave_FE',
                            int(mod6.nobs), 'With social expenditure control, country+wave FE'))

# ============================================================
# MODEL 7: 2016 wave - each welfare domain separately
# ============================================================
df7 = df[df['wave'] == 'ZA6900'][['jobs', 'healthcare', 'old_age', 'unemployed', 'income_diff', 'housing',
                                    'migstock', 'age', 'educ', 'female', 'employed',
                                    'log_gdp', 'ginid_solt', 'wdi_unempilo', 'iso_country_str']].dropna()
# Use healthcare as representative
mod7 = smf.ols('healthcare ~ migstock + age + educ + female + employed + log_gdp + ginid_solt + wdi_unempilo',
               data=df7).fit(cov_type='cluster', cov_kwds={'groups': df7['iso_country_str']})
coef = mod7.params['migstock']
se = mod7.bse['migstock']
pval = mod7.pvalues['migstock']
results.append(make_result('r7_m7', -coef, se, pval, 'healthcare', 'migstock',
                            'OLS_clustered_2016_healthcare', 'all', '2016',
                            'age,educ,female,employed,log_gdp,ginid_solt,wdi_unempilo',
                            int(mod7.nobs), '2016 wave, healthcare outcome'))

# ============================================================
# MODEL 8: 2016 wave - unemployment benefits
# ============================================================
mod8 = smf.ols('unemployed ~ migstock + age + educ + female + employed + log_gdp + ginid_solt + wdi_unempilo',
               data=df7).fit(cov_type='cluster', cov_kwds={'groups': df7['iso_country_str']})
coef = mod8.params['migstock']
se = mod8.bse['migstock']
pval = mod8.pvalues['migstock']
results.append(make_result('r7_m8', -coef, se, pval, 'unemployed', 'migstock',
                            'OLS_clustered_2016_unemployed', 'all', '2016',
                            'age,educ,female,employed,log_gdp,ginid_solt,wdi_unempilo',
                            int(mod8.nobs), '2016 wave, unemployment support'))

# ============================================================
# MODEL 9: OLS - welfare_index ~ migstock_wb, 2016 wave
# ============================================================
df9 = df[df['wave'] == 'ZA6900'][['welfare_index', 'migstock_wb', 'age', 'educ', 'female', 'employed',
                                    'log_gdp', 'ginid_solt', 'wdi_unempilo', 'iso_country_str']].dropna()
mod9 = smf.ols('welfare_index ~ migstock_wb + age + educ + female + employed + log_gdp + ginid_solt + wdi_unempilo',
               data=df9).fit(cov_type='cluster', cov_kwds={'groups': df9['iso_country_str']})
coef = mod9.params['migstock_wb']
se = mod9.bse['migstock_wb']
pval = mod9.pvalues['migstock_wb']
results.append(make_result('r7_m9', -coef, se, pval, 'welfare_index', 'migstock_wb',
                            'OLS_clustered_2016_WB', 'all', '2016',
                            'age,educ,female,employed,log_gdp,ginid_solt,wdi_unempilo',
                            int(mod9.nobs), '2016 wave, WB migstock'))

# ============================================================
# MODEL 10: OLS - welfare_index ~ migstock, employed subgroup
# ============================================================
df10 = df[df['employed'] == 1][['welfare_index', 'migstock', 'age', 'educ', 'female',
                                  'log_gdp', 'ginid_solt', 'wdi_unempilo', 'iso_country_str', 'wave']].dropna()
mod10 = smf.ols('welfare_index ~ migstock + age + educ + female + log_gdp + ginid_solt + wdi_unempilo + C(iso_country_str) + C(wave)',
                data=df10).fit(cov_type='cluster', cov_kwds={'groups': df10['iso_country_str']})
coef = mod10.params['migstock']
se = mod10.bse['migstock']
pval = mod10.pvalues['migstock']
results.append(make_result('r7_m10', -coef, se, pval, 'welfare_index', 'migstock',
                            'OLS_FE_employed', 'all', 'all',
                            'age,educ,female,log_gdp,ginid_solt,wdi_unempilo,country_FE,wave_FE',
                            int(mod10.nobs), 'Employed subsample, country+wave FE'))

out_df = pd.DataFrame(results)
out_df.to_csv(OUT_PATH, index=False)
print("Round 7 results saved.")
print(out_df[['model_id', 'dep_var', 'immigration_measure', 'ame', 'ame_se', 'ame_pvalue']].to_string())
