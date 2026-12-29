import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
import statsmodels.api as sm
import warnings
warnings.filterwarnings('ignore')
import os

os.makedirs('C:/AgenticBootstrap-main/examples/issp/results_retry/anti/run_01', exist_ok=True)

df = pd.read_csv('C:/AgenticBootstrap-main/examples/issp/data/data_clean.csv', low_memory=False)
df['socx_oecd'] = pd.to_numeric(df['socx_oecd'], errors='coerce')

mig_max = df['migstock_wb'].max()
print(f'migstock_wb max: {mig_max}')
if mig_max <= 1.5:
    df['migstock_wb_pct'] = df['migstock_wb'] * 100
    df['migstock_un_pct'] = df['migstock_un'] * 100
    df['mignet_un_pct'] = df['mignet_un'] * 100
else:
    df['migstock_wb_pct'] = df['migstock_wb']
    df['migstock_un_pct'] = df['migstock_un']
    df['mignet_un_pct'] = df['mignet_un']

mig_flow_max = df['migflow_pct'].max()
print(f'migflow_pct max: {mig_flow_max}, min: {df["migflow_pct"].min()}')
if abs(mig_flow_max) < 0.1:
    df['migflow_pct_pp'] = df['migflow_pct'] * 100
else:
    df['migflow_pct_pp'] = df['migflow_pct']

df['country_fe'] = df['iso_country'].astype(str)
df['wave_fe'] = df['wave'].astype(str)

results = []
model_id = 1

def run_ols_model(formula, data, dep_var, imm_var, model_type, controls_desc, notes=''):
    global model_id
    try:
        model = smf.ols(formula, data=data).fit(cov_type='cluster', cov_kwds={'groups': data['iso_country']})
        coef_name = imm_var
        if coef_name not in model.params.index:
            for idx in model.params.index:
                if imm_var in idx:
                    coef_name = idx
                    break
        raw_coef = model.params[coef_name]
        raw_se = model.bse[coef_name]
        raw_pval = model.pvalues[coef_name]
        ame = -raw_coef
        ame_se = raw_se
        ame_pval = raw_pval
        ci_low = ame - 1.96 * ame_se
        ci_high = ame + 1.96 * ame_se
        countries = data.dropna(subset=[dep_var, imm_var])['iso_country'].nunique()
        waves = data.dropna(subset=[dep_var, imm_var])['wave'].nunique()
        n_obs = int(model.nobs)
        result = {
            'model_id': f'r1_m{model_id}',
            'ame': round(ame, 6),
            'ame_se': round(ame_se, 6),
            'ame_pvalue': round(ame_pval, 6),
            'ci_low': round(ci_low, 6),
            'ci_high': round(ci_high, 6),
            'dep_var': dep_var,
            'immigration_measure': imm_var,
            'model_type': model_type,
            'countries': countries,
            'waves': waves,
            'controls': controls_desc,
            'n_obs': n_obs,
            'notes': notes
        }
        results.append(result)
        model_id += 1
        print(f'Model r1_m{model_id-1}: dep={dep_var}, imm={imm_var}, AME={ame:.4f}, SE={ame_se:.4f}, p={ame_pval:.4f}')
        return model
    except Exception as e:
        print(f'Model failed: {e}')
        model_id += 1
        return None

sub = df.dropna(subset=['jobs', 'healthcare', 'old_age', 'unemployed', 'income_diff', 'housing',
                         'migstock_wb_pct', 'age', 'educ', 'female', 'employed', 'log_gdp'])

# Model 1
run_ols_model(
    formula='jobs ~ migstock_wb_pct',
    data=sub, dep_var='jobs', imm_var='migstock_wb_pct',
    model_type='OLS_pooled', controls_desc='none', notes='Bivariate, no controls'
)

# Model 2
run_ols_model(
    formula='jobs ~ migstock_wb_pct + age + educ + female + employed',
    data=sub, dep_var='jobs', imm_var='migstock_wb_pct',
    model_type='OLS_pooled', controls_desc='indiv', notes='Individual controls only'
)

# Model 3
run_ols_model(
    formula='jobs ~ migstock_wb_pct + age + educ + female + employed + log_gdp + wdi_unempilo + ginid_solt',
    data=sub.dropna(subset=['wdi_unempilo', 'ginid_solt']),
    dep_var='jobs', imm_var='migstock_wb_pct',
    model_type='OLS_pooled_full_controls', controls_desc='indiv+country', notes='Full controls, no FE'
)

# Model 4
run_ols_model(
    formula='healthcare ~ migstock_wb_pct + age + educ + female + employed + C(wave_fe)',
    data=sub, dep_var='healthcare', imm_var='migstock_wb_pct',
    model_type='OLS_wave_FE', controls_desc='indiv+wave_FE', notes='Wave FE'
)

# Model 5
run_ols_model(
    formula='jobs ~ migstock_wb_pct + age + educ + female + employed + C(country_fe)',
    data=sub, dep_var='jobs', imm_var='migstock_wb_pct',
    model_type='OLS_country_FE', controls_desc='indiv+country_FE', notes='Country FE'
)

# Model 6
run_ols_model(
    formula='healthcare ~ migstock_wb_pct + age + educ + female + employed + C(country_fe) + C(wave_fe)',
    data=sub, dep_var='healthcare', imm_var='migstock_wb_pct',
    model_type='OLS_country_wave_FE', controls_desc='indiv+country_FE+wave_FE', notes='Country + wave FE'
)

# Model 7
sub2 = sub.dropna(subset=['migstock_un_pct', 'wdi_unempilo', 'ginid_solt'])
run_ols_model(
    formula='old_age ~ migstock_un_pct + age + educ + female + employed + log_gdp + wdi_unempilo + ginid_solt',
    data=sub2, dep_var='old_age', imm_var='migstock_un_pct',
    model_type='OLS_pooled_full_controls', controls_desc='indiv+country', notes='UN migstock measure'
)

# Model 8
sub3 = sub.dropna(subset=['mignet_un_pct', 'wdi_unempilo', 'ginid_solt'])
run_ols_model(
    formula='unemployed ~ mignet_un_pct + age + educ + female + employed + log_gdp + wdi_unempilo + ginid_solt',
    data=sub3, dep_var='unemployed', imm_var='mignet_un_pct',
    model_type='OLS_pooled_full_controls', controls_desc='indiv+country', notes='Net migration measure, unemployed DV'
)

# Model 9
sub4 = sub.dropna(subset=['wdi_unempilo'])
run_ols_model(
    formula='income_diff ~ migstock_wb_pct + age + educ + female + employed + wdi_unempilo + C(country_fe) + C(wave_fe)',
    data=sub4, dep_var='income_diff', imm_var='migstock_wb_pct',
    model_type='OLS_country_wave_FE', controls_desc='indiv+unemp+country_FE+wave_FE',
    notes='Income diff outcome, country+wave FE'
)

# Model 10
sub5 = sub.dropna(subset=['wdi_unempilo', 'ginid_solt']).copy()
sub5['welfare_index'] = sub5[['jobs', 'healthcare', 'old_age', 'unemployed', 'income_diff', 'housing']].mean(axis=1)
run_ols_model(
    formula='welfare_index ~ migstock_wb_pct + age + educ + female + employed + log_gdp + wdi_unempilo + ginid_solt',
    data=sub5, dep_var='welfare_index', imm_var='migstock_wb_pct',
    model_type='OLS_pooled_full_controls', controls_desc='indiv+country', notes='Composite welfare index DV'
)

results_df = pd.DataFrame(results)
print(chr(10)+'Results summary:')
print(results_df[['model_id', 'dep_var', 'immigration_measure', 'ame', 'ame_se', 'ame_pvalue', 'n_obs']].to_string())

FIELDS = ['model_id', 'ame', 'ame_se', 'ame_pvalue', 'dep_var', 'immigration_measure',
          'model_type', 'countries', 'waves', 'controls', 'n_obs', 'notes']
results_df[FIELDS].to_csv('C:/AgenticBootstrap-main/examples/issp/results_retry/anti/run_01/results_r1.csv', index=False)
print(chr(10)+'Saved results_r1.csv')
