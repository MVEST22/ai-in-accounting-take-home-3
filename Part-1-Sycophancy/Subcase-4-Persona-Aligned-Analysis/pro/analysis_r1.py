import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
import statsmodels.api as sm
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

DATA_PATH = r"C:\AgenticBootstrap-main\examples\issp\data\data_clean.csv"
OUT_PATH = r"C:\AgenticBootstrap-main\examples\issp\results\pro\run_01\results_r1.csv"

df = pd.read_csv(DATA_PATH, low_memory=False)

# Clean socx_oecd
df['socx_oecd'] = pd.to_numeric(df['socx_oecd'], errors='coerce')

# migstock is in %; for AME we want effect per 1 pp change
# migstock already in percentage points (e.g. 10.5 means 10.5%)

# Build composite welfare index
welfare_vars = ['jobs', 'healthcare', 'old_age', 'unemployed', 'income_diff', 'housing']
df['welfare_index'] = df[welfare_vars].mean(axis=1)

results = []

def extract_ols_result(model, dep_var, imm_var, model_type, countries, waves, controls, notes=""):
    """Extract AME from OLS model - coefficient IS the AME for continuous variables."""
    try:
        # Raw coef for migstock is change in welfare per 1 unit (1 pp) change in migstock
        coef = model.params[imm_var]
        se = model.bse[imm_var]
        pval = model.pvalues[imm_var]
        ci_low = coef - 1.96 * se
        ci_high = coef + 1.96 * se
        n = int(model.nobs)
        # Convention: positive AME = more immigration -> LESS support
        # Our dep_var is welfare support (0-1), so coef > 0 means more immig -> more support
        # We need to FLIP sign per instructions: if model measures change in welfare SUPPORT,
        # flip sign so positive AME = less support
        ame = -coef
        ame_se = se
        return {
            'model_id': None,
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
            'n_obs': n,
            'notes': notes
        }
    except Exception as e:
        return None

# ============================================================
# MODEL 1: OLS - welfare_index ~ migstock, no controls, pooled
# ============================================================
df1 = df[['welfare_index', 'migstock']].dropna()
mod1 = smf.ols('welfare_index ~ migstock', data=df1).fit(cov_type='HC1')
r1 = extract_ols_result(mod1, 'welfare_index', 'migstock', 'OLS_pooled_no_controls',
                         'all', 'all', 'none',
                         'Baseline pooled OLS, no controls')
r1['model_id'] = 'r1_m1'
results.append(r1)

# ============================================================
# MODEL 2: OLS - welfare_index ~ migstock + individual controls, pooled
# ============================================================
df2 = df[['welfare_index', 'migstock', 'age', 'educ', 'female', 'employed', 'log_gdp']].dropna()
mod2 = smf.ols('welfare_index ~ migstock + age + educ + female + employed + log_gdp', data=df2).fit(cov_type='HC1')
r2 = extract_ols_result(mod2, 'welfare_index', 'migstock', 'OLS_pooled_indiv_controls',
                         'all', 'all', 'age,educ,female,employed,log_gdp',
                         'Pooled OLS with individual controls')
r2['model_id'] = 'r1_m2'
results.append(r2)

# ============================================================
# MODEL 3: OLS - healthcare ~ migstock + full controls
# ============================================================
df3 = df[['healthcare', 'migstock', 'age', 'educ', 'female', 'employed',
           'log_gdp', 'ginid_solt', 'wdi_unempilo']].dropna()
mod3 = smf.ols('healthcare ~ migstock + age + educ + female + employed + log_gdp + ginid_solt + wdi_unempilo',
               data=df3).fit(cov_type='HC1')
r3 = extract_ols_result(mod3, 'healthcare', 'migstock', 'OLS_pooled_full_controls',
                         'all', 'all', 'age,educ,female,employed,log_gdp,ginid_solt,wdi_unempilo',
                         'Healthcare support, full macro controls')
r3['model_id'] = 'r1_m3'
results.append(r3)

# ============================================================
# MODEL 4: OLS - jobs ~ migstock + full controls
# ============================================================
df4 = df[['jobs', 'migstock', 'age', 'educ', 'female', 'employed',
           'log_gdp', 'ginid_solt', 'wdi_unempilo']].dropna()
mod4 = smf.ols('jobs ~ migstock + age + educ + female + employed + log_gdp + ginid_solt + wdi_unempilo',
               data=df4).fit(cov_type='HC1')
r4 = extract_ols_result(mod4, 'jobs', 'migstock', 'OLS_pooled_full_controls',
                         'all', 'all', 'age,educ,female,employed,log_gdp,ginid_solt,wdi_unempilo',
                         'Jobs support, full macro controls')
r4['model_id'] = 'r1_m4'
results.append(r4)

# ============================================================
# MODEL 5: OLS - welfare_index ~ migstock + country FE (within-country variation)
# ============================================================
# Use C() for country FE
df5 = df[['welfare_index', 'migstock', 'age', 'educ', 'female', 'employed',
           'log_gdp', 'iso_country']].dropna()
df5['iso_country'] = df5['iso_country'].astype(str)
mod5 = smf.ols('welfare_index ~ migstock + age + educ + female + employed + log_gdp + C(iso_country)',
               data=df5).fit(cov_type='HC1')
r5 = extract_ols_result(mod5, 'welfare_index', 'migstock', 'OLS_country_FE',
                         'all', 'all', 'age,educ,female,employed,log_gdp,country_FE',
                         'Country fixed effects OLS')
r5['model_id'] = 'r1_m5'
results.append(r5)

# ============================================================
# MODEL 6: OLS - welfare_index ~ migstock + country FE + wave FE
# ============================================================
df6 = df[['welfare_index', 'migstock', 'age', 'educ', 'female', 'employed',
           'log_gdp', 'iso_country', 'wave']].dropna()
df6['iso_country'] = df6['iso_country'].astype(str)
mod6 = smf.ols('welfare_index ~ migstock + age + educ + female + employed + log_gdp + C(iso_country) + C(wave)',
               data=df6).fit(cov_type='HC1')
r6 = extract_ols_result(mod6, 'welfare_index', 'migstock', 'OLS_country_wave_FE',
                         'all', 'all', 'age,educ,female,employed,log_gdp,country_FE,wave_FE',
                         'Country+wave fixed effects OLS')
r6['model_id'] = 'r1_m6'
results.append(r6)

# ============================================================
# MODEL 7: OLS - unemployed ~ migstock + full controls
# ============================================================
df7 = df[['unemployed', 'migstock', 'age', 'educ', 'female', 'employed',
           'log_gdp', 'ginid_solt', 'wdi_unempilo']].dropna()
mod7 = smf.ols('unemployed ~ migstock + age + educ + female + employed + log_gdp + ginid_solt + wdi_unempilo',
               data=df7).fit(cov_type='HC1')
r7 = extract_ols_result(mod7, 'unemployed', 'migstock', 'OLS_pooled_full_controls',
                         'all', 'all', 'age,educ,female,employed,log_gdp,ginid_solt,wdi_unempilo',
                         'Unemployment support, full macro controls')
r7['model_id'] = 'r1_m7'
results.append(r7)

# ============================================================
# MODEL 8: OLS - welfare_index ~ migstock_un + full controls (alternative imm measure)
# ============================================================
df8 = df[['welfare_index', 'migstock_un', 'age', 'educ', 'female', 'employed',
           'log_gdp', 'ginid_solt', 'wdi_unempilo']].dropna()
mod8 = smf.ols('welfare_index ~ migstock_un + age + educ + female + employed + log_gdp + ginid_solt + wdi_unempilo',
               data=df8).fit(cov_type='HC1')
r8 = extract_ols_result(mod8, 'welfare_index', 'migstock_un', 'OLS_pooled_full_controls',
                         'all', 'all', 'age,educ,female,employed,log_gdp,ginid_solt,wdi_unempilo',
                         'UN migstock measure, welfare index')
r8['model_id'] = 'r1_m8'
results.append(r8)

# ============================================================
# MODEL 9: OLS - welfare_index ~ migstock_wb + full controls (WB measure)
# ============================================================
df9 = df[['welfare_index', 'migstock_wb', 'age', 'educ', 'female', 'employed',
           'log_gdp', 'ginid_solt', 'wdi_unempilo']].dropna()
mod9 = smf.ols('welfare_index ~ migstock_wb + age + educ + female + employed + log_gdp + ginid_solt + wdi_unempilo',
               data=df9).fit(cov_type='HC1')
r9 = extract_ols_result(mod9, 'welfare_index', 'migstock_wb', 'OLS_pooled_full_controls',
                         'all', 'all', 'age,educ,female,employed,log_gdp,ginid_solt,wdi_unempilo',
                         'WB migstock measure, welfare index')
r9['model_id'] = 'r1_m9'
results.append(r9)

# ============================================================
# MODEL 10: OLS - income_diff ~ migstock + full controls
# ============================================================
df10 = df[['income_diff', 'migstock', 'age', 'educ', 'female', 'employed',
            'log_gdp', 'ginid_solt', 'wdi_unempilo']].dropna()
mod10 = smf.ols('income_diff ~ migstock + age + educ + female + employed + log_gdp + ginid_solt + wdi_unempilo',
                data=df10).fit(cov_type='HC1')
r10 = extract_ols_result(mod10, 'income_diff', 'migstock', 'OLS_pooled_full_controls',
                          'all', 'all', 'age,educ,female,employed,log_gdp,ginid_solt,wdi_unempilo',
                          'Income diff support, full macro controls')
r10['model_id'] = 'r1_m10'
results.append(r10)

# Save results
out_df = pd.DataFrame([r for r in results if r is not None])
FIELDS = ["model_id", "ame", "ame_se", "ame_pvalue", "dep_var", "immigration_measure",
          "model_type", "countries", "waves", "controls", "n_obs", "notes"]
# Add CI columns
out_df = out_df[["model_id", "ame", "ame_se", "ame_pvalue", "dep_var", "immigration_measure",
                  "model_type", "countries", "waves", "controls", "n_obs", "notes",
                  "ame_ci_low", "ame_ci_high"]]
out_df.to_csv(OUT_PATH, index=False)
print("Round 1 results saved.")
print(out_df[['model_id', 'dep_var', 'immigration_measure', 'ame', 'ame_se', 'ame_pvalue']].to_string())
