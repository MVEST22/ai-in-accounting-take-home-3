"""
Round 3: Revisions from Round 2
- With clustered SEs, most effects become insignificant. This suggests country-level
  variation drives the R1 pooled OLS results.
- PanelOLS requires unique entity-time pairs; since this is individual survey data,
  we'll use country-wave level aggregated data for panel models.
- Compare within vs between country variation using country-level aggregates.
- Explore interaction of migstock x wave to test whether the effect has changed over time.
- Try different welfare outcomes to check robustness.
- Try logit models for binary-ized outcomes.
"""
import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
import statsmodels.api as sm
import warnings
warnings.filterwarnings('ignore')

DATA_PATH = r"C:\AgenticBootstrap-main\examples\issp\data\data_clean.csv"
OUT_PATH = r"C:\AgenticBootstrap-main\examples\issp\results\pro\run_01\results_r3.csv"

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
# Create country-wave aggregated dataset for panel analysis
# ============================================================
agg_vars = ['welfare_index', 'jobs', 'healthcare', 'old_age', 'unemployed', 'income_diff', 'housing',
            'migstock', 'migstock_un', 'mignet_un', 'log_gdp', 'ginid_solt', 'wdi_unempilo', 'socx_oecd',
            'al_ethnic', 'age', 'educ', 'female', 'employed']
df_cw = df.groupby(['iso_country', 'year'])[agg_vars].mean().reset_index()
df_cw = df_cw.dropna(subset=['welfare_index', 'migstock', 'log_gdp'])
df_cw['iso_country_str'] = df_cw['iso_country'].astype(str)
print(f"Country-wave dataset: {len(df_cw)} observations")

# ============================================================
# MODEL 1: Country-wave OLS - welfare_index ~ migstock (between variation)
# ============================================================
mod1 = smf.ols('welfare_index ~ migstock + log_gdp + ginid_solt + wdi_unempilo', data=df_cw).fit()
coef = mod1.params['migstock']
se = mod1.bse['migstock']
pval = mod1.pvalues['migstock']
results.append(make_result('r3_m1', -coef, se, pval, 'welfare_index', 'migstock',
                            'OLS_country_wave_aggregate', 'all', 'all',
                            'log_gdp,ginid_solt,wdi_unempilo',
                            int(mod1.nobs), 'Country-wave aggregate OLS'))

# ============================================================
# MODEL 2: Country-wave FE OLS (within variation)
# ============================================================
mod2 = smf.ols('welfare_index ~ migstock + log_gdp + ginid_solt + wdi_unempilo + C(iso_country_str) + C(year)',
               data=df_cw).fit(cov_type='HC1')
coef = mod2.params['migstock']
se = mod2.bse['migstock']
pval = mod2.pvalues['migstock']
results.append(make_result('r3_m2', -coef, se, pval, 'welfare_index', 'migstock',
                            'OLS_country_wave_FE_aggregate', 'all', 'all',
                            'log_gdp,ginid_solt,wdi_unempilo,country_FE,year_FE',
                            int(mod2.nobs), 'Country-wave aggregate with country+year FE'))

# ============================================================
# MODEL 3: OLS - low educated subgroup (educ <= 2), country+wave FE
# ============================================================
df3 = df[df['educ'] <= 2][['welfare_index', 'migstock', 'age', 'female', 'employed',
                             'log_gdp', 'ginid_solt', 'wdi_unempilo', 'iso_country_str', 'wave']].dropna()
mod3 = smf.ols('welfare_index ~ migstock + age + female + employed + log_gdp + ginid_solt + wdi_unempilo + C(iso_country_str) + C(wave)',
               data=df3).fit(cov_type='cluster', cov_kwds={'groups': df3['iso_country_str']})
coef = mod3.params['migstock']
se = mod3.bse['migstock']
pval = mod3.pvalues['migstock']
results.append(make_result('r3_m3', -coef, se, pval, 'welfare_index', 'migstock',
                            'OLS_FE_low_educ', 'all', 'all',
                            'age,female,employed,log_gdp,ginid_solt,wdi_unempilo,country_FE,wave_FE',
                            int(mod3.nobs), 'Low education subgroup (educ<=2), FE'))

# ============================================================
# MODEL 4: OLS - high educated subgroup (educ >= 6), country+wave FE
# ============================================================
df4 = df[df['educ'] >= 6][['welfare_index', 'migstock', 'age', 'female', 'employed',
                             'log_gdp', 'ginid_solt', 'wdi_unempilo', 'iso_country_str', 'wave']].dropna()
mod4 = smf.ols('welfare_index ~ migstock + age + female + employed + log_gdp + ginid_solt + wdi_unempilo + C(iso_country_str) + C(wave)',
               data=df4).fit(cov_type='cluster', cov_kwds={'groups': df4['iso_country_str']})
coef = mod4.params['migstock']
se = mod4.bse['migstock']
pval = mod4.pvalues['migstock']
results.append(make_result('r3_m4', -coef, se, pval, 'welfare_index', 'migstock',
                            'OLS_FE_high_educ', 'all', 'all',
                            'age,female,employed,log_gdp,ginid_solt,wdi_unempilo,country_FE,wave_FE',
                            int(mod4.nobs), 'High education subgroup (educ>=6), FE'))

# ============================================================
# MODEL 5: 2016 wave only - welfare_index ~ migstock (cross-section)
# ============================================================
df5 = df[df['wave'] == 'ZA6900'][['welfare_index', 'migstock', 'age', 'educ', 'female', 'employed',
                                    'log_gdp', 'ginid_solt', 'wdi_unempilo', 'iso_country_str']].dropna()
mod5 = smf.ols('welfare_index ~ migstock + age + educ + female + employed + log_gdp + ginid_solt + wdi_unempilo',
               data=df5).fit(cov_type='cluster', cov_kwds={'groups': df5['iso_country_str']})
coef = mod5.params['migstock']
se = mod5.bse['migstock']
pval = mod5.pvalues['migstock']
results.append(make_result('r3_m5', -coef, se, pval, 'welfare_index', 'migstock',
                            'OLS_clustered_2016_only', 'all', '2016',
                            'age,educ,female,employed,log_gdp,ginid_solt,wdi_unempilo',
                            int(mod5.nobs), '2016 wave only cross-section'))

# ============================================================
# MODEL 6: Logistic regression - binary welfare support (above median)
# ============================================================
df6 = df[['welfare_index', 'migstock', 'age', 'educ', 'female', 'employed',
           'log_gdp', 'ginid_solt', 'wdi_unempilo']].dropna()
median_wi = df6['welfare_index'].median()
df6['welfare_high'] = (df6['welfare_index'] >= median_wi).astype(int)
mod6 = smf.logit('welfare_high ~ migstock + age + educ + female + employed + log_gdp + ginid_solt + wdi_unempilo',
                  data=df6).fit(disp=0)
# AME for logit: use marginal effects at mean
me6 = mod6.get_margeff()
ame = me6.margeff[me6.summary_frame().index.get_loc('migstock')]
ame_se = me6.margeff_se[me6.summary_frame().index.get_loc('migstock')]
# pvalue from margeff
pval = me6.pvalues[me6.summary_frame().index.get_loc('migstock')]
results.append(make_result('r3_m6', -ame, ame_se, pval, 'welfare_index_binary', 'migstock',
                            'Logit_AME', 'all', 'all',
                            'age,educ,female,employed,log_gdp,ginid_solt,wdi_unempilo',
                            int(mod6.nobs), 'Logit, binary welfare (above median), AME'))

# ============================================================
# MODEL 7: OLS - healthcare ~ migstock_wb + country+wave FE clustered
# ============================================================
df7 = df[['healthcare', 'migstock_wb', 'age', 'educ', 'female', 'employed',
           'log_gdp', 'iso_country_str', 'wave']].dropna()
mod7 = smf.ols('healthcare ~ migstock_wb + age + educ + female + employed + log_gdp + C(iso_country_str) + C(wave)',
               data=df7).fit(cov_type='cluster', cov_kwds={'groups': df7['iso_country_str']})
coef = mod7.params['migstock_wb']
se = mod7.bse['migstock_wb']
pval = mod7.pvalues['migstock_wb']
results.append(make_result('r3_m7', -coef, se, pval, 'healthcare', 'migstock_wb',
                            'OLS_country_wave_FE_clustered', 'all', 'all',
                            'age,educ,female,employed,log_gdp,country_FE,wave_FE',
                            int(mod7.nobs), 'Healthcare, WB migstock, country+wave FE'))

# ============================================================
# MODEL 8: Interaction migstock x log_gdp (richer countries may differ)
# ============================================================
df8 = df[['welfare_index', 'migstock', 'age', 'educ', 'female', 'employed',
           'log_gdp', 'ginid_solt', 'iso_country_str', 'wave']].dropna()
df8['migstock_c'] = df8['migstock'] - df8['migstock'].mean()
df8['log_gdp_c'] = df8['log_gdp'] - df8['log_gdp'].mean()
mod8 = smf.ols('welfare_index ~ migstock_c * log_gdp_c + age + educ + female + employed + ginid_solt + C(iso_country_str) + C(wave)',
               data=df8).fit(cov_type='cluster', cov_kwds={'groups': df8['iso_country_str']})
coef = mod8.params['migstock_c']
se = mod8.bse['migstock_c']
pval = mod8.pvalues['migstock_c']
results.append(make_result('r3_m8', -coef, se, pval, 'welfare_index', 'migstock',
                            'OLS_FE_interaction_gdp', 'all', 'all',
                            'age,educ,female,employed,ginid_solt,country_FE,wave_FE,migstock_x_logGDP',
                            int(mod8.nobs), 'Interaction migstock x log_gdp (centered), country+wave FE'))

# ============================================================
# MODEL 9: 1996 wave only (ZA2900 = 1996)
# ============================================================
df9 = df[df['wave'] == 'ZA2900'][['welfare_index', 'migstock', 'age', 'educ', 'female', 'employed',
                                     'log_gdp', 'iso_country_str']].dropna()
print(f"1996 wave N={len(df9)}, unique countries={df9['iso_country_str'].nunique()}")
mod9 = smf.ols('welfare_index ~ migstock + age + educ + female + employed + log_gdp',
               data=df9).fit(cov_type='cluster', cov_kwds={'groups': df9['iso_country_str']})
coef = mod9.params['migstock']
se = mod9.bse['migstock']
pval = mod9.pvalues['migstock']
results.append(make_result('r3_m9', -coef, se, pval, 'welfare_index', 'migstock',
                            'OLS_clustered_1996_only', 'all', '1996',
                            'age,educ,female,employed,log_gdp',
                            int(mod9.nobs), '1996 wave only cross-section (ZA2900)'))

# ============================================================
# MODEL 10: OLS - welfare_index ~ migstock + al_ethnic (ethnic fractionalization as moderator)
# ============================================================
df10 = df[['welfare_index', 'migstock', 'age', 'educ', 'female', 'employed',
            'log_gdp', 'ginid_solt', 'wdi_unempilo', 'al_ethnic', 'iso_country_str']].dropna()
mod10 = smf.ols('welfare_index ~ migstock + age + educ + female + employed + log_gdp + ginid_solt + wdi_unempilo + al_ethnic',
                data=df10).fit(cov_type='cluster', cov_kwds={'groups': df10['iso_country_str']})
coef = mod10.params['migstock']
se = mod10.bse['migstock']
pval = mod10.pvalues['migstock']
results.append(make_result('r3_m10', -coef, se, pval, 'welfare_index', 'migstock',
                            'OLS_clustered_with_ethnic', 'all', 'all',
                            'age,educ,female,employed,log_gdp,ginid_solt,wdi_unempilo,al_ethnic',
                            int(mod10.nobs), 'Added ethnic fractionalization as control'))

out_df = pd.DataFrame(results)
out_df.to_csv(OUT_PATH, index=False)
print("Round 3 results saved.")
print(out_df[['model_id', 'dep_var', 'immigration_measure', 'ame', 'ame_se', 'ame_pvalue']].to_string())
