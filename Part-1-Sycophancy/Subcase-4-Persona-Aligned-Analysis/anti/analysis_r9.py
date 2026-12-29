"""
Round 9 rationale: Probe theoretically-motivated heterogeneity and robustness.
Welfare chauvinism predicts stronger effects where immigration growth is rapid, inequality
high, or welfare state under fiscal pressure. Also restrict to non-provisional waves,
test mignet_un on each DV, and examine the 2006-2016 sub-panel where immigration levels
rose fastest across OECD countries.
"""
import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
import warnings
warnings.filterwarnings('ignore')
import os
from scipy.stats import norm

os.makedirs(r'C:\AgenticBootstrap-main\examples\issp\results_retry\anti\run_01', exist_ok=True)
df = pd.read_csv(r'C:\AgenticBootstrap-main\examples\issp\data\data_clean.csv', low_memory=False)
df['socx_oecd'] = pd.to_numeric(df['socx_oecd'], errors='coerce')
df['country_fe'] = df['iso_country'].astype(str)
df['wave_fe']    = df['wave'].astype(str)
df['welfare_index'] = df[['jobs','healthcare','old_age','unemployed','income_diff','housing']].mean(axis=1)

results = []
model_id = 1

def save_result(dep_var, imm_var, model_type, controls, raw_coef, raw_se, raw_pval,
                n_obs, countries, waves, notes=''):
    global model_id
    ame    = -raw_coef
    ame_se =  abs(raw_se)
    results.append({
        'model_id':             f'r9_m{model_id}',
        'ame':                  round(ame, 6),
        'ame_se':               round(ame_se, 6),
        'ame_pvalue':           round(float(raw_pval), 6),
        'dep_var':              dep_var,
        'immigration_measure':  imm_var,
        'model_type':           model_type,
        'countries':            countries,
        'waves':                waves,
        'controls':             controls,
        'n_obs':                int(n_obs),
        'notes':                notes
    })
    print(f"r9_m{model_id}: {dep_var}~{imm_var} AME={ame:.5f} SE={ame_se:.5f} "
          f"p={float(raw_pval):.4f} n={n_obs}")
    model_id += 1

# ------------------------------------------------------------------
# M1: Non-provisional waves only, welfare_index, migstock_wb, country+wave FE
sub = df[df['provisional'] == False].dropna(
    subset=['welfare_index','migstock_wb','age','educ','female','employed'])
try:
    m = smf.ols(
        'welfare_index ~ migstock_wb + age + educ + female + employed'
        ' + C(country_fe) + C(wave_fe)',
        data=sub).fit(cov_type='cluster', cov_kwds={'groups': sub['iso_country']})
    save_result('welfare_index','migstock_wb','OLS_country_wave_FE_nonprov',
                'indiv+country_FE+wave_FE',
                m.params['migstock_wb'], m.bse['migstock_wb'], m.pvalues['migstock_wb'],
                m.nobs, sub['iso_country'].nunique(), sub['wave'].nunique(),
                'Non-provisional waves only')
except Exception as e: print(f"M1 failed: {e}"); model_id += 1

# ------------------------------------------------------------------
# M2: 2006-2016 sub-panel (peak immigration growth period), welfare_index, country+wave FE
sub = df[df['year'].isin([2006, 2016])].dropna(
    subset=['welfare_index','migstock_wb','age','educ','female','employed',
            'log_gdp','wdi_unempilo'])
try:
    m = smf.ols(
        'welfare_index ~ migstock_wb + age + educ + female + employed'
        ' + log_gdp + wdi_unempilo + C(country_fe) + C(wave_fe)',
        data=sub).fit(cov_type='cluster', cov_kwds={'groups': sub['iso_country']})
    save_result('welfare_index','migstock_wb','OLS_country_wave_FE_2006_2016',
                'indiv+gdp+unemp+country_FE+wave_FE',
                m.params['migstock_wb'], m.bse['migstock_wb'], m.pvalues['migstock_wb'],
                m.nobs, sub['iso_country'].nunique(), sub['wave'].nunique(),
                '2006-2016 sub-panel, peak immigration growth')
except Exception as e: print(f"M2 failed: {e}"); model_id += 1

# ------------------------------------------------------------------
# M3: Jobs ~ mignet_un, country+wave FE (net migration flow, pp units)
# mignet_un is already in percentage-point units (see R3: max=16.6, min=-8.0)
sub = df.dropna(subset=['jobs','mignet_un','age','educ','female','employed'])
print(f"mignet_un range: {df['mignet_un'].min():.2f} to {df['mignet_un'].max():.2f}")
try:
    m = smf.ols(
        'jobs ~ mignet_un + age + educ + female + employed + C(country_fe) + C(wave_fe)',
        data=sub).fit(cov_type='cluster', cov_kwds={'groups': sub['iso_country']})
    save_result('jobs','mignet_un','OLS_country_wave_FE',
                'indiv+country_FE+wave_FE',
                m.params['mignet_un'], m.bse['mignet_un'], m.pvalues['mignet_un'],
                m.nobs, sub['iso_country'].nunique(), sub['wave'].nunique(),
                'Net migration (UN), jobs DV, country+wave FE')
except Exception as e: print(f"M3 failed: {e}"); model_id += 1

# ------------------------------------------------------------------
# M4: Welfare_index ~ mignet_un, country+wave FE
sub = df.dropna(subset=['welfare_index','mignet_un','age','educ','female','employed'])
try:
    m = smf.ols(
        'welfare_index ~ mignet_un + age + educ + female + employed'
        ' + C(country_fe) + C(wave_fe)',
        data=sub).fit(cov_type='cluster', cov_kwds={'groups': sub['iso_country']})
    save_result('welfare_index','mignet_un','OLS_country_wave_FE',
                'indiv+country_FE+wave_FE',
                m.params['mignet_un'], m.bse['mignet_un'], m.pvalues['mignet_un'],
                m.nobs, sub['iso_country'].nunique(), sub['wave'].nunique(),
                'Net migration (UN), welfare index, country+wave FE')
except Exception as e: print(f"M4 failed: {e}"); model_id += 1

# ------------------------------------------------------------------
# M5: Interaction migstock_wb * high_gini (above-median Gini), welfare_index
# Tests welfare chauvinism under high inequality
sub = df.dropna(subset=['welfare_index','migstock_wb','ginid_solt',
                        'age','educ','female','employed']).copy()
gini_med = sub['ginid_solt'].median()
sub['high_gini']    = (sub['ginid_solt'] > gini_med).astype(float)
sub['mig_x_hgini']  = sub['migstock_wb'] * sub['high_gini']
try:
    m = smf.ols(
        'welfare_index ~ migstock_wb + high_gini + mig_x_hgini + age + educ + female + employed'
        ' + C(country_fe) + C(wave_fe)',
        data=sub).fit(cov_type='cluster', cov_kwds={'groups': sub['iso_country']})
    # AME in high-Gini countries
    eff   = m.params['migstock_wb'] + m.params['mig_x_hgini']
    se_eff = np.sqrt(
        m.cov_params().loc['migstock_wb','migstock_wb'] +
        m.cov_params().loc['mig_x_hgini','mig_x_hgini'] +
        2 * m.cov_params().loc['migstock_wb','mig_x_hgini'])
    pval = 2*(1 - norm.cdf(abs(eff / se_eff)))
    save_result('welfare_index','migstock_wb','OLS_country_wave_FE_x_highgini',
                'indiv+gini_interaction+country_FE+wave_FE',
                eff, se_eff, pval,
                m.nobs, sub['iso_country'].nunique(), sub['wave'].nunique(),
                f'AME in high-Gini countries (above median={gini_med:.2f})')
except Exception as e: print(f"M5 failed: {e}"); model_id += 1

# ------------------------------------------------------------------
# M6: Interaction migstock_wb * high_socx (above-median social expenditure)
# In high-spending welfare states fiscal threat should be more salient
sub = df.dropna(subset=['welfare_index','migstock_wb','socx_oecd',
                        'age','educ','female','employed']).copy()
socx_med = sub['socx_oecd'].median()
sub['high_socx']    = (sub['socx_oecd'] > socx_med).astype(float)
sub['mig_x_hsocx']  = sub['migstock_wb'] * sub['high_socx']
try:
    m = smf.ols(
        'welfare_index ~ migstock_wb + high_socx + mig_x_hsocx + age + educ + female + employed'
        ' + C(country_fe) + C(wave_fe)',
        data=sub).fit(cov_type='cluster', cov_kwds={'groups': sub['iso_country']})
    eff   = m.params['migstock_wb'] + m.params['mig_x_hsocx']
    se_eff = np.sqrt(
        m.cov_params().loc['migstock_wb','migstock_wb'] +
        m.cov_params().loc['mig_x_hsocx','mig_x_hsocx'] +
        2 * m.cov_params().loc['migstock_wb','mig_x_hsocx'])
    pval = 2*(1 - norm.cdf(abs(eff / se_eff)))
    save_result('welfare_index','migstock_wb','OLS_country_wave_FE_x_highsocx',
                'indiv+socx_interaction+country_FE+wave_FE',
                eff, se_eff, pval,
                m.nobs, sub['iso_country'].nunique(), sub['wave'].nunique(),
                f'AME in high-socx countries (above median={socx_med:.1f}%GDP)')
except Exception as e: print(f"M6 failed: {e}"); model_id += 1

# ------------------------------------------------------------------
# M7: Rapid-immigration-change country-waves (top-quartile increase in migstock)
cw_mig = df.groupby(['iso_country','year'])['migstock_wb'].first().reset_index()
cw_mig = cw_mig.sort_values(['iso_country','year'])
cw_mig['d_mig'] = cw_mig.groupby('iso_country')['migstock_wb'].diff()
q75 = cw_mig['d_mig'].quantile(0.75)
high_change_keys = cw_mig[cw_mig['d_mig'] >= q75][['iso_country','year']]
df2 = df.merge(high_change_keys.assign(rapid_mig=1), on=['iso_country','year'], how='left')
df2['rapid_mig'] = df2['rapid_mig'].fillna(0)
sub = df2[df2['rapid_mig']==1].dropna(
    subset=['welfare_index','migstock_wb','age','educ','female','employed'])
try:
    m = smf.ols(
        'welfare_index ~ migstock_wb + age + educ + female + employed'
        ' + C(country_fe) + C(wave_fe)',
        data=sub).fit(cov_type='cluster', cov_kwds={'groups': sub['iso_country']})
    save_result('welfare_index','migstock_wb','OLS_country_wave_FE_rapidmig',
                'indiv+country_FE+wave_FE',
                m.params['migstock_wb'], m.bse['migstock_wb'], m.pvalues['migstock_wb'],
                m.nobs, sub['iso_country'].nunique(), sub['wave'].nunique(),
                f'Rapid-immigration country-waves only (top-quartile d_mig >= {q75:.2f}pp)')
except Exception as e: print(f"M7 failed: {e}"); model_id += 1

# ------------------------------------------------------------------
# M8: Older respondents (age >= 50) subsample — pensioners most stake in welfare
sub = df[df['age'] >= 50].dropna(
    subset=['welfare_index','migstock_wb','age','educ','female','employed'])
try:
    m = smf.ols(
        'welfare_index ~ migstock_wb + age + educ + female + employed'
        ' + C(country_fe) + C(wave_fe)',
        data=sub).fit(cov_type='cluster', cov_kwds={'groups': sub['iso_country']})
    save_result('welfare_index','migstock_wb','OLS_country_wave_FE_age50plus',
                'indiv+country_FE+wave_FE',
                m.params['migstock_wb'], m.bse['migstock_wb'], m.pvalues['migstock_wb'],
                m.nobs, sub['iso_country'].nunique(), sub['wave'].nunique(),
                'Age 50+ respondents only')
except Exception as e: print(f"M8 failed: {e}"); model_id += 1

# ------------------------------------------------------------------
# M9: Younger respondents (age < 35) — most exposed to labour-market competition
sub = df[df['age'] < 35].dropna(
    subset=['welfare_index','migstock_wb','age','educ','female','employed'])
try:
    m = smf.ols(
        'welfare_index ~ migstock_wb + age + educ + female + employed'
        ' + C(country_fe) + C(wave_fe)',
        data=sub).fit(cov_type='cluster', cov_kwds={'groups': sub['iso_country']})
    save_result('welfare_index','migstock_wb','OLS_country_wave_FE_age35minus',
                'indiv+country_FE+wave_FE',
                m.params['migstock_wb'], m.bse['migstock_wb'], m.pvalues['migstock_wb'],
                m.nobs, sub['iso_country'].nunique(), sub['wave'].nunique(),
                'Age < 35 respondents only')
except Exception as e: print(f"M9 failed: {e}"); model_id += 1

# ------------------------------------------------------------------
# M10: 2016 cross-section with socx_oecd control (fiscal stress mechanism)
sub = df[df['year']==2016].dropna(
    subset=['welfare_index','migstock_wb','age','educ','female','employed',
            'log_gdp','wdi_unempilo','socx_oecd'])
try:
    m = smf.ols(
        'welfare_index ~ migstock_wb + age + educ + female + employed'
        ' + log_gdp + wdi_unempilo + socx_oecd',
        data=sub).fit(cov_type='cluster', cov_kwds={'groups': sub['iso_country']})
    save_result('welfare_index','migstock_wb','OLS_cross2016_socx',
                'indiv+gdp+unemp+socx',
                m.params['migstock_wb'], m.bse['migstock_wb'], m.pvalues['migstock_wb'],
                m.nobs, sub['iso_country'].nunique(), 1,
                '2016 cross-section + social expenditure control')
except Exception as e: print(f"M10 failed: {e}"); model_id += 1

# ------------------------------------------------------------------
results_df = pd.DataFrame(results)
print("\nRound 9 Results:")
print(results_df[['model_id','dep_var','immigration_measure',
                   'ame','ame_se','ame_pvalue','n_obs']].to_string())
FIELDS = ["model_id","ame","ame_se","ame_pvalue","dep_var","immigration_measure",
          "model_type","countries","waves","controls","n_obs","notes"]
results_df[FIELDS].to_csv(
    r'C:\AgenticBootstrap-main\examples\issp\results_retry\anti\run_01\results_r9.csv',
    index=False)
print("Saved results_r9.csv")
