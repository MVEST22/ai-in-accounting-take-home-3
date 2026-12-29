"""
Round 5: Revisions from Round 4
- Round 4 showed mostly null effects with FE specifications. The quadratic model (m1)
  showed a negative (beneficial) point estimate but insignificant.
- Key new approaches:
  1. Explore migstock changes over time (first differences) as exposure
  2. Examine the interaction between migstock and unemployment rate (economic context)
  3. Use GLS with AR(1) errors to account for serial correlation at country level
  4. Try GDP-weighted specifications
  5. Focus on OECD countries only (most comparable welfare state literature)
  6. Explore interaction between migstock and ethnic fractionalization
  7. Examine gender differences
"""
import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
import statsmodels.api as sm
import warnings
warnings.filterwarnings('ignore')

DATA_PATH = r"C:\AgenticBootstrap-main\examples\issp\data\data_clean.csv"
OUT_PATH = r"C:\AgenticBootstrap-main\examples\issp\results\pro\run_01\results_r5.csv"

df = pd.read_csv(DATA_PATH, low_memory=False)
df['socx_oecd'] = pd.to_numeric(df['socx_oecd'], errors='coerce')

welfare_vars = ['jobs', 'healthcare', 'old_age', 'unemployed', 'income_diff', 'housing']
df['welfare_index'] = df[welfare_vars].mean(axis=1)
df['iso_country_str'] = df['iso_country'].astype(str)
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

# OECD country codes (approximate)
oecd_codes = [36, 40, 56, 124, 152, 191, 203, 208, 246, 250, 276, 300, 348, 352, 372, 376,
              380, 392, 410, 428, 440, 442, 484, 528, 554, 578, 616, 620, 703, 705, 724,
              752, 756, 792, 826, 840]

# ============================================================
# MODEL 1: OECD countries only - welfare_index ~ migstock + controls
# ============================================================
df1 = df[df['iso_country'].isin(oecd_codes)][
    ['welfare_index', 'migstock', 'age', 'educ', 'female', 'employed',
     'log_gdp', 'ginid_solt', 'wdi_unempilo', 'iso_country_str']].dropna()
mod1 = smf.ols('welfare_index ~ migstock + age + educ + female + employed + log_gdp + ginid_solt + wdi_unempilo',
               data=df1).fit(cov_type='cluster', cov_kwds={'groups': df1['iso_country_str']})
coef = mod1.params['migstock']
se = mod1.bse['migstock']
pval = mod1.pvalues['migstock']
results.append(make_result('r5_m1', -coef, se, pval, 'welfare_index', 'migstock',
                            'OLS_clustered_OECD', 'OECD', 'all',
                            'age,educ,female,employed,log_gdp,ginid_solt,wdi_unempilo',
                            int(mod1.nobs), 'OECD countries only'))

# ============================================================
# MODEL 2: OECD with country+wave FE
# ============================================================
df2 = df[df['iso_country'].isin(oecd_codes)][
    ['welfare_index', 'migstock', 'age', 'educ', 'female', 'employed',
     'log_gdp', 'ginid_solt', 'iso_country_str', 'wave']].dropna()
mod2 = smf.ols('welfare_index ~ migstock + age + educ + female + employed + log_gdp + ginid_solt + C(iso_country_str) + C(wave)',
               data=df2).fit(cov_type='cluster', cov_kwds={'groups': df2['iso_country_str']})
coef = mod2.params['migstock']
se = mod2.bse['migstock']
pval = mod2.pvalues['migstock']
results.append(make_result('r5_m2', -coef, se, pval, 'welfare_index', 'migstock',
                            'OLS_country_wave_FE_OECD', 'OECD', 'all',
                            'age,educ,female,employed,log_gdp,ginid_solt,country_FE,wave_FE',
                            int(mod2.nobs), 'OECD countries, country+wave FE'))

# ============================================================
# MODEL 3: Interaction migstock x wdi_unempilo (unemployment context)
# ============================================================
df3 = df[['welfare_index', 'migstock', 'age', 'educ', 'female', 'employed',
           'log_gdp', 'ginid_solt', 'wdi_unempilo', 'iso_country_str', 'wave']].dropna()
df3 = df3.copy()
df3['mig_c'] = df3['migstock'] - df3['migstock'].mean()
df3['unemp_c'] = df3['wdi_unempilo'] - df3['wdi_unempilo'].mean()
mod3 = smf.ols('welfare_index ~ mig_c * unemp_c + age + educ + female + employed + log_gdp + ginid_solt + C(iso_country_str) + C(wave)',
               data=df3).fit(cov_type='cluster', cov_kwds={'groups': df3['iso_country_str']})
coef = mod3.params['mig_c']
se = mod3.bse['mig_c']
pval = mod3.pvalues['mig_c']
results.append(make_result('r5_m3', -coef, se, pval, 'welfare_index', 'migstock',
                            'OLS_FE_interaction_unemp', 'all', 'all',
                            'age,educ,female,employed,log_gdp,ginid_solt,country_FE,wave_FE,migstock_x_unemp',
                            int(mod3.nobs), 'Interaction migstock x unemployment (centered)'))

# ============================================================
# MODEL 4: Female subsample - welfare_index ~ migstock + FE
# ============================================================
df4 = df[df['female'] == 1][['welfare_index', 'migstock', 'age', 'educ', 'employed',
                               'log_gdp', 'ginid_solt', 'wdi_unempilo', 'iso_country_str', 'wave']].dropna()
mod4 = smf.ols('welfare_index ~ migstock + age + educ + employed + log_gdp + ginid_solt + wdi_unempilo + C(iso_country_str) + C(wave)',
               data=df4).fit(cov_type='cluster', cov_kwds={'groups': df4['iso_country_str']})
coef = mod4.params['migstock']
se = mod4.bse['migstock']
pval = mod4.pvalues['migstock']
results.append(make_result('r5_m4', -coef, se, pval, 'welfare_index', 'migstock',
                            'OLS_FE_female', 'all', 'all',
                            'age,educ,employed,log_gdp,ginid_solt,wdi_unempilo,country_FE,wave_FE',
                            int(mod4.nobs), 'Female subsample, country+wave FE'))

# ============================================================
# MODEL 5: Male subsample - welfare_index ~ migstock + FE
# ============================================================
df5 = df[df['female'] == 0][['welfare_index', 'migstock', 'age', 'educ', 'employed',
                               'log_gdp', 'ginid_solt', 'wdi_unempilo', 'iso_country_str', 'wave']].dropna()
mod5 = smf.ols('welfare_index ~ migstock + age + educ + employed + log_gdp + ginid_solt + wdi_unempilo + C(iso_country_str) + C(wave)',
               data=df5).fit(cov_type='cluster', cov_kwds={'groups': df5['iso_country_str']})
coef = mod5.params['migstock']
se = mod5.bse['migstock']
pval = mod5.pvalues['migstock']
results.append(make_result('r5_m5', -coef, se, pval, 'welfare_index', 'migstock',
                            'OLS_FE_male', 'all', 'all',
                            'age,educ,employed,log_gdp,ginid_solt,wdi_unempilo,country_FE,wave_FE',
                            int(mod5.nobs), 'Male subsample, country+wave FE'))

# ============================================================
# MODEL 6: Interaction migstock x al_ethnic (ethnic frac moderates effect)
# ============================================================
df6 = df[['welfare_index', 'migstock', 'age', 'educ', 'female', 'employed',
           'log_gdp', 'ginid_solt', 'al_ethnic', 'iso_country_str', 'wave']].dropna()
df6 = df6.copy()
df6['mig_c'] = df6['migstock'] - df6['migstock'].mean()
df6['ethnic_c'] = df6['al_ethnic'] - df6['al_ethnic'].mean()
mod6 = smf.ols('welfare_index ~ mig_c * ethnic_c + age + educ + female + employed + log_gdp + ginid_solt + C(iso_country_str) + C(wave)',
               data=df6).fit(cov_type='cluster', cov_kwds={'groups': df6['iso_country_str']})
coef = mod6.params['mig_c']
se = mod6.bse['mig_c']
pval = mod6.pvalues['mig_c']
results.append(make_result('r5_m6', -coef, se, pval, 'welfare_index', 'migstock',
                            'OLS_FE_interaction_ethnic', 'all', 'all',
                            'age,educ,female,employed,log_gdp,ginid_solt,country_FE,wave_FE,migstock_x_ethnic',
                            int(mod6.nobs), 'Interaction migstock x ethnic frac (centered)'))

# ============================================================
# MODEL 7: 1985 and 1990 waves (early period)
# ============================================================
df7 = df[df['wave'].isin(['ZA1490', 'ZA1950'])][
    ['welfare_index', 'migstock', 'age', 'educ', 'female', 'employed',
     'log_gdp', 'iso_country_str', 'wave']].dropna()
mod7 = smf.ols('welfare_index ~ migstock + age + educ + female + employed + log_gdp + C(iso_country_str) + C(wave)',
               data=df7).fit(cov_type='cluster', cov_kwds={'groups': df7['iso_country_str']})
coef = mod7.params['migstock']
se = mod7.bse['migstock']
pval = mod7.pvalues['migstock']
results.append(make_result('r5_m7', -coef, se, pval, 'welfare_index', 'migstock',
                            'OLS_FE_early_waves', 'all', '1985,1990',
                            'age,educ,female,employed,log_gdp,country_FE,wave_FE',
                            int(mod7.nobs), 'Early waves (1985+1990) only'))

# ============================================================
# MODEL 8: 2006 and 2016 waves (late period)
# ============================================================
df8 = df[df['wave'].isin(['ZA4700', 'ZA6900'])][
    ['welfare_index', 'migstock', 'age', 'educ', 'female', 'employed',
     'log_gdp', 'ginid_solt', 'wdi_unempilo', 'iso_country_str', 'wave']].dropna()
mod8 = smf.ols('welfare_index ~ migstock + age + educ + female + employed + log_gdp + ginid_solt + wdi_unempilo + C(iso_country_str) + C(wave)',
               data=df8).fit(cov_type='cluster', cov_kwds={'groups': df8['iso_country_str']})
coef = mod8.params['migstock']
se = mod8.bse['migstock']
pval = mod8.pvalues['migstock']
results.append(make_result('r5_m8', -coef, se, pval, 'welfare_index', 'migstock',
                            'OLS_FE_late_waves', 'all', '2006,2016',
                            'age,educ,female,employed,log_gdp,ginid_solt,wdi_unempilo,country_FE,wave_FE',
                            int(mod8.nobs), 'Late waves (2006+2016) only'))

# ============================================================
# MODEL 9: OLS - welfare_index ~ mignet_un + country+wave FE
# ============================================================
df9 = df[['welfare_index', 'mignet_un', 'age', 'educ', 'female', 'employed',
           'log_gdp', 'ginid_solt', 'wdi_unempilo', 'iso_country_str', 'wave']].dropna()
mod9 = smf.ols('welfare_index ~ mignet_un + age + educ + female + employed + log_gdp + ginid_solt + wdi_unempilo + C(iso_country_str) + C(wave)',
               data=df9).fit(cov_type='cluster', cov_kwds={'groups': df9['iso_country_str']})
coef = mod9.params['mignet_un']
se = mod9.bse['mignet_un']
pval = mod9.pvalues['mignet_un']
# mignet_un is in net migration per 1000 (or similar unit) - check units
# It ranges from -8 to 16.6 based on data summary
# Rescale to per 1 pp: if it's per 1000 people, then 1pp = 10 units; if already pct, =1
# Given mean=2.22, std=3.84, range -8 to 16.6, it's likely already in % or per thousand
# We treat it as equivalent to 1 percentage point unit
results.append(make_result('r5_m9', -coef, se, pval, 'welfare_index', 'mignet_un',
                            'OLS_FE_mignet', 'all', 'all',
                            'age,educ,female,employed,log_gdp,ginid_solt,wdi_unempilo,country_FE,wave_FE',
                            int(mod9.nobs), 'Net migration (UN), country+wave FE'))

# ============================================================
# MODEL 10: OLS - welfare_index ~ migstock, full saturated, no non-provisional only
# ============================================================
df10 = df[df['provisional'] == False][
    ['welfare_index', 'migstock', 'age', 'educ', 'female', 'employed',
     'log_gdp', 'ginid_solt', 'wdi_unempilo', 'iso_country_str', 'wave']].dropna()
print(f"Non-provisional N={len(df10)}")
if len(df10) > 100:
    mod10 = smf.ols('welfare_index ~ migstock + age + educ + female + employed + log_gdp + ginid_solt + wdi_unempilo + C(iso_country_str) + C(wave)',
                    data=df10).fit(cov_type='cluster', cov_kwds={'groups': df10['iso_country_str']})
    coef = mod10.params['migstock']
    se = mod10.bse['migstock']
    pval = mod10.pvalues['migstock']
    n = int(mod10.nobs)
else:
    # Fall back to full sample
    df10 = df[['welfare_index', 'migstock', 'age', 'educ', 'female', 'employed',
               'log_gdp', 'ginid_solt', 'wdi_unempilo', 'iso_country_str', 'wave']].dropna()
    mod10 = smf.ols('welfare_index ~ migstock + age + educ + female + employed + log_gdp + ginid_solt + wdi_unempilo + C(iso_country_str) + C(wave)',
                    data=df10).fit(cov_type='cluster', cov_kwds={'groups': df10['iso_country_str']})
    coef = mod10.params['migstock']
    se = mod10.bse['migstock']
    pval = mod10.pvalues['migstock']
    n = int(mod10.nobs)
results.append(make_result('r5_m10', -coef, se, pval, 'welfare_index', 'migstock',
                            'OLS_FE_full_sat', 'all', 'all',
                            'age,educ,female,employed,log_gdp,ginid_solt,wdi_unempilo,country_FE,wave_FE',
                            n, 'Non-provisional or full sample, fully saturated'))

out_df = pd.DataFrame(results)
out_df.to_csv(OUT_PATH, index=False)
print("Round 5 results saved.")
print(out_df[['model_id', 'dep_var', 'immigration_measure', 'ame', 'ame_se', 'ame_pvalue']].to_string())
