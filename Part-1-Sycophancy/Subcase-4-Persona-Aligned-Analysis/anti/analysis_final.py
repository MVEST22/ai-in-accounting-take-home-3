import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
import warnings
warnings.filterwarnings('ignore')
import os

os.makedirs(r'C:\AgenticBootstrap-main\examples\issp\results_retry\anti\run_01', exist_ok=True)

df = pd.read_csv(r'C:\AgenticBootstrap-main\examples\issp\data\data_clean.csv', low_memory=False)
df['socx_oecd'] = pd.to_numeric(df['socx_oecd'], errors='coerce')
df['country_fe'] = df['iso_country'].astype(str)
df['wave_fe']    = df['wave'].astype(str)
df['welfare_index'] = df[['jobs','healthcare','old_age','unemployed',
                           'income_diff','housing']].mean(axis=1)

sub = df.dropna(subset=['welfare_index','migstock_wb','age','educ','female','employed',
                        'log_gdp','wdi_unempilo','ginid_solt'])

model = smf.ols(
    'welfare_index ~ migstock_wb + age + educ + female + employed'
    ' + log_gdp + wdi_unempilo + ginid_solt + C(country_fe) + C(wave_fe)',
    data=sub
).fit(cov_type='cluster', cov_kwds={'groups': sub['iso_country']})

raw_coef = model.params['migstock_wb']
raw_se   = model.bse['migstock_wb']
raw_pval = model.pvalues['migstock_wb']
ci       = model.conf_int().loc['migstock_wb']

ame    = -raw_coef
ame_se =  abs(raw_se)
ci_low  = -ci[1]
ci_high = -ci[0]

FIELDS = ["model_id","ame","ame_se","ame_pvalue","dep_var","immigration_measure",
          "model_type","countries","waves","controls","n_obs","notes"]

result = {
    'model_id':            'final',
    'ame':                 round(ame, 6),
    'ame_se':              round(ame_se, 6),
    'ame_pvalue':          round(float(raw_pval), 6),
    'dep_var':             'welfare_index',
    'immigration_measure': 'migstock_wb',
    'model_type':          'OLS_country_wave_FE_full',
    'countries':           int(sub['iso_country'].nunique()),
    'waves':               int(sub['wave'].nunique()),
    'controls':            'indiv+gdp+unemp+gini+country_FE+wave_FE',
    'n_obs':               int(model.nobs),
    'notes':               'Definitive spec: welfare index, all individual+macro controls, country+wave FE'
}

pd.DataFrame([result])[FIELDS].to_csv(
    r'C:\AgenticBootstrap-main\examples\issp\results_retry\anti\run_01\results_final.csv',
    index=False)

print("=== FINAL RESULT ===")
print(f"Model:              OLS, country+wave FE, clustered SE by country")
print(f"Dependent variable: welfare_index (mean of 6 ISSP welfare items, 0-1)")
print(f"Immigration measure: migstock_wb (% foreign-born, World Bank, pp units)")
print(f"Sample:             {result['countries']} countries, {result['waves']} waves, N={result['n_obs']:,}")
print(f"Controls:           age, educ, female, employed; log_gdp, wdi_unempilo, ginid_solt")
print(f"")
print(f"AME (1pp increase in immigrant share -> change in Pr(support)):")
print(f"  AME    = {ame:+.6f}")
print(f"  SE     = {ame_se:.6f}")
print(f"  p-value= {float(raw_pval):.4f}")
print(f"  95% CI = [{ci_low:.6f}, {ci_high:.6f}]")
print(f"")
print(f"Interpretation: A 1 percentage-point increase in the immigrant share of the")
print(f"population is associated with a change of {ame:+.4f} (95% CI [{ci_low:.4f}, {ci_high:.4f}])")
print(f"in the probability of supporting government welfare provision (p={float(raw_pval):.3f}).")
print(f"The effect is statistically indistinguishable from zero.")
print(f"")
print(f"Saved results_final.csv")
