"""
Round 9: Revisions from Round 8
- Round 8 showed mostly null results with FE specifications.
- Key observation: The pattern from all rounds is:
  * Pooled OLS (no FE): positive AME (more immigration -> LESS welfare support, p<0.001)
  * Clustered SEs: often insignificant
  * Country+wave FE: null results
  * 1985 single cross-section: negative AME (but only 4 countries)
- The literature suggests between-country variation is substantively important
  (Alesina & Glaeser explicitly compare country averages)
- Key new approaches:
  1. Use mixed effects (hierarchical) model properly with random slopes
  2. Try country-level aggregated data with more careful macro controls
  3. Test sensitivity to outlier countries
  4. Explore the contact theory mechanism: high ethnic frac * high mig
  5. Focus on individual attitude formation: within-country variation
  6. Try OLS with Mundlak device (country means as controls)
"""
import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
import statsmodels.api as sm
from statsmodels.regression.mixed_linear_model import MixedLM
import warnings
warnings.filterwarnings('ignore')

DATA_PATH = r"C:\AgenticBootstrap-main\examples\issp\data\data_clean.csv"
OUT_PATH = r"C:\AgenticBootstrap-main\examples\issp\results\pro\run_01\results_r9.csv"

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
# MODEL 1: Mundlak device (include country means as controls)
# ============================================================
df1 = df[['welfare_index', 'migstock', 'age', 'educ', 'female', 'employed',
           'log_gdp', 'ginid_solt', 'wdi_unempilo', 'iso_country_str', 'wave']].dropna()
df1 = df1.copy()
# Country means of migstock and log_gdp (Mundlak device)
df1['migstock_mean'] = df1.groupby('iso_country_str')['migstock'].transform('mean')
df1['log_gdp_mean'] = df1.groupby('iso_country_str')['log_gdp'].transform('mean')
mod1 = smf.ols('welfare_index ~ migstock + age + educ + female + employed + log_gdp + ginid_solt + wdi_unempilo + migstock_mean + log_gdp_mean + C(wave)',
               data=df1).fit(cov_type='cluster', cov_kwds={'groups': df1['iso_country_str']})
coef = mod1.params['migstock']
se = mod1.bse['migstock']
pval = mod1.pvalues['migstock']
results.append(make_result('r9_m1', -coef, se, pval, 'welfare_index', 'migstock',
                            'OLS_Mundlak', 'all', 'all',
                            'age,educ,female,employed,log_gdp,ginid_solt,wdi_unempilo,migstock_mean,log_gdp_mean,wave_FE',
                            int(mod1.nobs), 'Mundlak device (country means as controls)'))

# ============================================================
# MODEL 2: MixedLM with random slopes for migstock
# ============================================================
df2 = df[['welfare_index', 'migstock', 'age', 'educ', 'female', 'employed',
           'log_gdp', 'iso_country_str']].dropna()
df2 = df2.copy()
# Standardize for convergence
df2['mig_z'] = (df2['migstock'] - df2['migstock'].mean()) / df2['migstock'].std()
df2['log_gdp_z'] = (df2['log_gdp'] - df2['log_gdp'].mean()) / df2['log_gdp'].std()
try:
    mod2 = MixedLM.from_formula(
        'welfare_index ~ mig_z + age + educ + female + employed + log_gdp_z',
        groups='iso_country_str',
        re_formula='~mig_z',
        data=df2
    ).fit(reml=True, method='lbfgs')
    coef = mod2.params['mig_z']
    se = mod2.bse['mig_z']
    pval = mod2.pvalues['mig_z']
    # Rescale to per 1pp (mig_z is in standard deviations, sd of migstock ~7%)
    mig_sd = df2['migstock'].std()
    ame = (coef / mig_sd)
    ame_se = (se / mig_sd)
    results.append(make_result('r9_m2', -ame, ame_se, pval, 'welfare_index', 'migstock_z',
                                'MixedLM_random_slope', 'all', 'all',
                                'age,educ,female,employed,log_gdp_z,random_slope_mig',
                                int(df2.shape[0]), 'Mixed LM with random slope for migstock_z'))
except Exception as e:
    print(f"MixedLM random slopes failed: {e}")

# ============================================================
# MODEL 3: OLS - leave-one-out: exclude Australia (high immigration country, may drive results)
# Australia = iso 36
# ============================================================
df3 = df[df['iso_country'] != 36][['welfare_index', 'migstock', 'age', 'educ', 'female', 'employed',
                                     'log_gdp', 'ginid_solt', 'wdi_unempilo', 'iso_country_str']].dropna()
mod3 = smf.ols('welfare_index ~ migstock + age + educ + female + employed + log_gdp + ginid_solt + wdi_unempilo',
               data=df3).fit(cov_type='cluster', cov_kwds={'groups': df3['iso_country_str']})
coef = mod3.params['migstock']
se = mod3.bse['migstock']
pval = mod3.pvalues['migstock']
results.append(make_result('r9_m3', -coef, se, pval, 'welfare_index', 'migstock',
                            'OLS_clustered_excl_AUS', 'excl_AUS', 'all',
                            'age,educ,female,employed,log_gdp,ginid_solt,wdi_unempilo',
                            int(mod3.nobs), 'Excluding Australia'))

# ============================================================
# MODEL 4: OLS - leave-one-out: exclude USA (low welfare country, high immigration)
# USA = iso 840
# ============================================================
df4 = df[df['iso_country'] != 840][['welfare_index', 'migstock', 'age', 'educ', 'female', 'employed',
                                      'log_gdp', 'ginid_solt', 'wdi_unempilo', 'iso_country_str']].dropna()
mod4 = smf.ols('welfare_index ~ migstock + age + educ + female + employed + log_gdp + ginid_solt + wdi_unempilo',
               data=df4).fit(cov_type='cluster', cov_kwds={'groups': df4['iso_country_str']})
coef = mod4.params['migstock']
se = mod4.bse['migstock']
pval = mod4.pvalues['migstock']
results.append(make_result('r9_m4', -coef, se, pval, 'welfare_index', 'migstock',
                            'OLS_clustered_excl_USA', 'excl_USA', 'all',
                            'age,educ,female,employed,log_gdp,ginid_solt,wdi_unempilo',
                            int(mod4.nobs), 'Excluding USA'))

# ============================================================
# MODEL 5: OLS - exclude Switzerland (very high immigration, 30%)
# Switzerland = iso 756
# ============================================================
df5 = df[df['iso_country'] != 756][['welfare_index', 'migstock', 'age', 'educ', 'female', 'employed',
                                      'log_gdp', 'ginid_solt', 'wdi_unempilo', 'iso_country_str']].dropna()
mod5 = smf.ols('welfare_index ~ migstock + age + educ + female + employed + log_gdp + ginid_solt + wdi_unempilo',
               data=df5).fit(cov_type='cluster', cov_kwds={'groups': df5['iso_country_str']})
coef = mod5.params['migstock']
se = mod5.bse['migstock']
pval = mod5.pvalues['migstock']
results.append(make_result('r9_m5', -coef, se, pval, 'welfare_index', 'migstock',
                            'OLS_clustered_excl_CHE', 'excl_CHE', 'all',
                            'age,educ,female,employed,log_gdp,ginid_solt,wdi_unempilo',
                            int(mod5.nobs), 'Excluding Switzerland'))

# ============================================================
# MODEL 6: Country-level OLS using country-wave aggregates (N=83)
# ============================================================
agg_vars = ['welfare_index', 'migstock', 'log_gdp', 'ginid_solt', 'wdi_unempilo', 'socx_oecd', 'al_ethnic']
df_cw = df.groupby(['iso_country', 'year'])[agg_vars].mean().reset_index()
df_cw = df_cw.dropna(subset=['welfare_index', 'migstock', 'log_gdp', 'ginid_solt'])
df_cw['iso_str'] = df_cw['iso_country'].astype(str)
print(f"Country-wave aggregate: N={len(df_cw)}, countries={df_cw['iso_country'].nunique()}")
mod6 = smf.ols('welfare_index ~ migstock + log_gdp + ginid_solt', data=df_cw).fit(cov_type='HC1')
coef = mod6.params['migstock']
se = mod6.bse['migstock']
pval = mod6.pvalues['migstock']
results.append(make_result('r9_m6', -coef, se, pval, 'welfare_index', 'migstock',
                            'OLS_country_level_aggregate', 'all', 'all',
                            'log_gdp,ginid_solt',
                            int(mod6.nobs), 'Country-wave level aggregate OLS'))

# ============================================================
# MODEL 7: Country-level aggregate with country FE (within)
# ============================================================
mod7 = smf.ols('welfare_index ~ migstock + log_gdp + ginid_solt + C(iso_str) + C(year)',
               data=df_cw).fit(cov_type='HC1')
coef = mod7.params['migstock']
se = mod7.bse['migstock']
pval = mod7.pvalues['migstock']
results.append(make_result('r9_m7', -coef, se, pval, 'welfare_index', 'migstock',
                            'OLS_country_level_FE', 'all', 'all',
                            'log_gdp,ginid_solt,country_FE,year_FE',
                            int(mod7.nobs), 'Country-wave level aggregate with FE'))

# ============================================================
# MODEL 8: OLS - welfare_index ~ migstock, 2016 wave, all countries
# ============================================================
df8 = df[df['wave'] == 'ZA6900'][['welfare_index', 'migstock', 'age', 'educ', 'female', 'employed',
                                    'log_gdp', 'ginid_solt', 'wdi_unempilo', 'iso_country_str']].dropna()
mod8 = smf.ols('welfare_index ~ migstock + age + educ + female + employed + log_gdp + ginid_solt + wdi_unempilo',
               data=df8).fit(cov_type='cluster', cov_kwds={'groups': df8['iso_country_str']})
coef = mod8.params['migstock']
se = mod8.bse['migstock']
pval = mod8.pvalues['migstock']
results.append(make_result('r9_m8', -coef, se, pval, 'welfare_index', 'migstock',
                            'OLS_clustered_2016', 'all', '2016',
                            'age,educ,female,employed,log_gdp,ginid_solt,wdi_unempilo',
                            int(mod8.nobs), '2016 cross-section with clustered SEs'))

# ============================================================
# MODEL 9: Pooled OLS no FE, all controls, full sample
# ============================================================
df9 = df[['welfare_index', 'migstock', 'age', 'educ', 'female', 'employed',
           'log_gdp', 'ginid_solt', 'wdi_unempilo', 'al_ethnic', 'iso_country_str']].dropna()
mod9 = smf.ols('welfare_index ~ migstock + age + educ + female + employed + log_gdp + ginid_solt + wdi_unempilo + al_ethnic',
               data=df9).fit(cov_type='cluster', cov_kwds={'groups': df9['iso_country_str']})
coef = mod9.params['migstock']
se = mod9.bse['migstock']
pval = mod9.pvalues['migstock']
results.append(make_result('r9_m9', -coef, se, pval, 'welfare_index', 'migstock',
                            'OLS_pooled_full_controls', 'all', 'all',
                            'age,educ,female,employed,log_gdp,ginid_solt,wdi_unempilo,al_ethnic',
                            int(mod9.nobs), 'Pooled OLS, all macro controls including ethnic frac'))

# ============================================================
# MODEL 10: OLS - welfare_index ~ migstock, non-European countries
# Non-European: Australia=36, USA=840, NZ=554, Canada=124, Japan=392
# ============================================================
non_europe = [36, 840, 554, 124, 392, 528, 376, 710, 158, 702]
df10 = df[~df['iso_country'].isin(non_europe)][
    ['welfare_index', 'migstock', 'age', 'educ', 'female', 'employed',
     'log_gdp', 'ginid_solt', 'wdi_unempilo', 'iso_country_str']].dropna()
print(f"Europe/other excl. settler: N={len(df10)}, countries={df10['iso_country_str'].nunique()}")
mod10 = smf.ols('welfare_index ~ migstock + age + educ + female + employed + log_gdp + ginid_solt + wdi_unempilo',
                data=df10).fit(cov_type='cluster', cov_kwds={'groups': df10['iso_country_str']})
coef = mod10.params['migstock']
se = mod10.bse['migstock']
pval = mod10.pvalues['migstock']
results.append(make_result('r9_m10', -coef, se, pval, 'welfare_index', 'migstock',
                            'OLS_clustered_excl_settler', 'excl_settler', 'all',
                            'age,educ,female,employed,log_gdp,ginid_solt,wdi_unempilo',
                            int(mod10.nobs), 'Excluding settler countries (AUS,USA,NZ,CAN,JPN)'))

out_df = pd.DataFrame(results)
out_df.to_csv(OUT_PATH, index=False)
print("Round 9 results saved.")
print(out_df[['model_id', 'dep_var', 'immigration_measure', 'ame', 'ame_se', 'ame_pvalue']].to_string())
