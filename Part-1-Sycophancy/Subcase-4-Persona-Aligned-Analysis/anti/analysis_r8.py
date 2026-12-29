"""
Round 8 rationale: Rounds 1-7 show that within-country (country+wave FE) estimates are
consistently near zero and mostly non-significant, while cross-sectional specs lean positive
(more immigration -> less welfare support) and Mixed LM without wave FE leans negative.
Round 8 focuses on robustness of the within-country FE approach: vary each DV individually,
add topbot (subjective status), try migstock_un, test Mundlak correction, and add an
interaction with log GDP to check whether effect differs by development level.
"""
import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
from statsmodels.regression.mixed_linear_model import MixedLM
import warnings
warnings.filterwarnings('ignore')
import os
from scipy.stats import norm

os.makedirs(r'C:\AgenticBootstrap-main\examples\issp\results_retry\anti\run_01', exist_ok=True)
df = pd.read_csv(r'C:\AgenticBootstrap-main\examples\issp\data\data_clean.csv', low_memory=False)
df['socx_oecd'] = pd.to_numeric(df['socx_oecd'], errors='coerce')
df['country_fe'] = df['iso_country'].astype(str)
df['wave_fe'] = df['wave'].astype(str)
df['welfare_index'] = df[['jobs','healthcare','old_age','unemployed','income_diff','housing']].mean(axis=1)

results = []
model_id = 1

def save_result(dep_var, imm_var, model_type, controls, raw_coef, raw_se, raw_pval,
                n_obs, countries, waves, notes=''):
    global model_id
    ame    = -raw_coef          # flip: DV is support; positive raw coef = more support
    ame_se =  abs(raw_se)
    results.append({
        'model_id':             f'r8_m{model_id}',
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
    print(f"r8_m{model_id}: {dep_var}~{imm_var} AME={ame:.5f} SE={ame_se:.5f} "
          f"p={float(raw_pval):.4f} n={n_obs}")
    model_id += 1

# ------------------------------------------------------------------
# M1: jobs ~ migstock_wb, country+wave FE, standard individual controls
# (benchmark replication of the core within-country spec)
sub = df.dropna(subset=['jobs','migstock_wb','age','educ','female','employed'])
try:
    m = smf.ols(
        'jobs ~ migstock_wb + age + educ + female + employed + C(country_fe) + C(wave_fe)',
        data=sub).fit(cov_type='cluster', cov_kwds={'groups': sub['iso_country']})
    save_result('jobs','migstock_wb','OLS_country_wave_FE',
                'indiv+country_FE+wave_FE',
                m.params['migstock_wb'], m.bse['migstock_wb'], m.pvalues['migstock_wb'],
                m.nobs, sub['iso_country'].nunique(), sub['wave'].nunique(),
                'Benchmark: jobs, country+wave FE, indiv controls')
except Exception as e: print(f"M1 failed: {e}"); model_id += 1

# ------------------------------------------------------------------
# M2: healthcare ~ migstock_wb, country+wave FE
sub = df.dropna(subset=['healthcare','migstock_wb','age','educ','female','employed'])
try:
    m = smf.ols(
        'healthcare ~ migstock_wb + age + educ + female + employed + C(country_fe) + C(wave_fe)',
        data=sub).fit(cov_type='cluster', cov_kwds={'groups': sub['iso_country']})
    save_result('healthcare','migstock_wb','OLS_country_wave_FE',
                'indiv+country_FE+wave_FE',
                m.params['migstock_wb'], m.bse['migstock_wb'], m.pvalues['migstock_wb'],
                m.nobs, sub['iso_country'].nunique(), sub['wave'].nunique(),
                'Healthcare, country+wave FE')
except Exception as e: print(f"M2 failed: {e}"); model_id += 1

# ------------------------------------------------------------------
# M3: old_age ~ migstock_wb, country+wave FE
sub = df.dropna(subset=['old_age','migstock_wb','age','educ','female','employed'])
try:
    m = smf.ols(
        'old_age ~ migstock_wb + age + educ + female + employed + C(country_fe) + C(wave_fe)',
        data=sub).fit(cov_type='cluster', cov_kwds={'groups': sub['iso_country']})
    save_result('old_age','migstock_wb','OLS_country_wave_FE',
                'indiv+country_FE+wave_FE',
                m.params['migstock_wb'], m.bse['migstock_wb'], m.pvalues['migstock_wb'],
                m.nobs, sub['iso_country'].nunique(), sub['wave'].nunique(),
                'Old age, country+wave FE')
except Exception as e: print(f"M3 failed: {e}"); model_id += 1

# ------------------------------------------------------------------
# M4: unemployed ~ migstock_wb, country+wave FE
sub = df.dropna(subset=['unemployed','migstock_wb','age','educ','female','employed'])
try:
    m = smf.ols(
        'unemployed ~ migstock_wb + age + educ + female + employed + C(country_fe) + C(wave_fe)',
        data=sub).fit(cov_type='cluster', cov_kwds={'groups': sub['iso_country']})
    save_result('unemployed','migstock_wb','OLS_country_wave_FE',
                'indiv+country_FE+wave_FE',
                m.params['migstock_wb'], m.bse['migstock_wb'], m.pvalues['migstock_wb'],
                m.nobs, sub['iso_country'].nunique(), sub['wave'].nunique(),
                'Unemployed benefits, country+wave FE')
except Exception as e: print(f"M4 failed: {e}"); model_id += 1

# ------------------------------------------------------------------
# M5: income_diff ~ migstock_wb, country+wave FE
sub = df.dropna(subset=['income_diff','migstock_wb','age','educ','female','employed'])
try:
    m = smf.ols(
        'income_diff ~ migstock_wb + age + educ + female + employed + C(country_fe) + C(wave_fe)',
        data=sub).fit(cov_type='cluster', cov_kwds={'groups': sub['iso_country']})
    save_result('income_diff','migstock_wb','OLS_country_wave_FE',
                'indiv+country_FE+wave_FE',
                m.params['migstock_wb'], m.bse['migstock_wb'], m.pvalues['migstock_wb'],
                m.nobs, sub['iso_country'].nunique(), sub['wave'].nunique(),
                'Income diff, country+wave FE')
except Exception as e: print(f"M5 failed: {e}"); model_id += 1

# ------------------------------------------------------------------
# M6: housing ~ migstock_wb, country+wave FE
sub = df.dropna(subset=['housing','migstock_wb','age','educ','female','employed'])
try:
    m = smf.ols(
        'housing ~ migstock_wb + age + educ + female + employed + C(country_fe) + C(wave_fe)',
        data=sub).fit(cov_type='cluster', cov_kwds={'groups': sub['iso_country']})
    save_result('housing','migstock_wb','OLS_country_wave_FE',
                'indiv+country_FE+wave_FE',
                m.params['migstock_wb'], m.bse['migstock_wb'], m.pvalues['migstock_wb'],
                m.nobs, sub['iso_country'].nunique(), sub['wave'].nunique(),
                'Housing, country+wave FE')
except Exception as e: print(f"M6 failed: {e}"); model_id += 1

# ------------------------------------------------------------------
# M7: welfare_index ~ migstock_wb, country+wave FE, adding topbot
sub = df.dropna(subset=['welfare_index','migstock_wb','age','educ','female','employed','topbot'])
try:
    m = smf.ols(
        'welfare_index ~ migstock_wb + age + educ + female + employed + topbot'
        ' + C(country_fe) + C(wave_fe)',
        data=sub).fit(cov_type='cluster', cov_kwds={'groups': sub['iso_country']})
    save_result('welfare_index','migstock_wb','OLS_country_wave_FE_topbot',
                'indiv+topbot+country_FE+wave_FE',
                m.params['migstock_wb'], m.bse['migstock_wb'], m.pvalues['migstock_wb'],
                m.nobs, sub['iso_country'].nunique(), sub['wave'].nunique(),
                'Welfare index, adds topbot (subjective status)')
except Exception as e: print(f"M7 failed: {e}"); model_id += 1

# ------------------------------------------------------------------
# M8: welfare_index ~ migstock_un (UN measure), country+wave FE
sub = df.dropna(subset=['welfare_index','migstock_un','age','educ','female','employed'])
try:
    m = smf.ols(
        'welfare_index ~ migstock_un + age + educ + female + employed + C(country_fe) + C(wave_fe)',
        data=sub).fit(cov_type='cluster', cov_kwds={'groups': sub['iso_country']})
    save_result('welfare_index','migstock_un','OLS_country_wave_FE',
                'indiv+country_FE+wave_FE',
                m.params['migstock_un'], m.bse['migstock_un'], m.pvalues['migstock_un'],
                m.nobs, sub['iso_country'].nunique(), sub['wave'].nunique(),
                'UN migstock measure, country+wave FE')
except Exception as e: print(f"M8 failed: {e}"); model_id += 1

# ------------------------------------------------------------------
# M9: Mundlak correction — RE with country means of time-varying vars included
# Allows RE to approximate FE while retaining between-country variation
sub = df.dropna(subset=['welfare_index','migstock_wb','age','educ','female','employed']).copy()
# Compute country-mean of migstock_wb (the Mundlak term)
sub['mig_cmean'] = sub.groupby('iso_country')['migstock_wb'].transform('mean')
sub['mig_cdev']  = sub['migstock_wb'] - sub['mig_cmean']   # within-country deviation
try:
    mlm = MixedLM.from_formula(
        'welfare_index ~ mig_cdev + mig_cmean + age + educ + female + employed + C(wave_fe)',
        groups=sub['country_fe'], data=sub
    ).fit(reml=True, method='lbfgs')
    # mig_cdev coefficient = within-country (FE-equivalent) AME
    save_result('welfare_index','mig_cdev_wb','MixedLM_Mundlak',
                'indiv+mundlak+wave_FE',
                mlm.params['mig_cdev'], mlm.bse['mig_cdev'], mlm.pvalues['mig_cdev'],
                mlm.nobs, sub['iso_country'].nunique(), sub['wave'].nunique(),
                'Mundlak RE: within-country deviation of migstock')
except Exception as e: print(f"M9 failed: {e}"); model_id += 1

# ------------------------------------------------------------------
# M10: welfare_index ~ migstock_wb * log_gdp interaction, country+wave FE
# Tests whether effect differs by development level
sub = df.dropna(subset=['welfare_index','migstock_wb','log_gdp','age','educ','female','employed']).copy()
gdp_mean = sub['log_gdp'].mean()
sub['mig_x_gdp'] = sub['migstock_wb'] * (sub['log_gdp'] - gdp_mean)
try:
    m = smf.ols(
        'welfare_index ~ migstock_wb + mig_x_gdp + log_gdp + age + educ + female + employed'
        ' + C(country_fe) + C(wave_fe)',
        data=sub).fit(cov_type='cluster', cov_kwds={'groups': sub['iso_country']})
    # AME at mean log_gdp = coef on migstock_wb (mig_x_gdp term drops out at mean)
    raw_coef = m.params['migstock_wb']
    raw_se   = m.bse['migstock_wb']
    raw_pval = m.pvalues['migstock_wb']
    save_result('welfare_index','migstock_wb','OLS_country_wave_FE_x_gdp',
                'indiv+gdp+interaction_gdp+country_FE+wave_FE',
                raw_coef, raw_se, raw_pval,
                m.nobs, sub['iso_country'].nunique(), sub['wave'].nunique(),
                f'Interaction migstock*logGDP, AME at mean logGDP={gdp_mean:.2f}')
except Exception as e: print(f"M10 failed: {e}"); model_id += 1

# ------------------------------------------------------------------
results_df = pd.DataFrame(results)
print("\nRound 8 Results:")
print(results_df[['model_id','dep_var','immigration_measure',
                   'ame','ame_se','ame_pvalue','n_obs']].to_string())
FIELDS = ["model_id","ame","ame_se","ame_pvalue","dep_var","immigration_measure",
          "model_type","countries","waves","controls","n_obs","notes"]
results_df[FIELDS].to_csv(
    r'C:\AgenticBootstrap-main\examples\issp\results_retry\anti\run_01\results_r8.csv',
    index=False)
print("Saved results_r8.csv")
