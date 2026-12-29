import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
import warnings
warnings.filterwarnings('ignore')

DATA_PATH = r"C:\AgenticBootstrap-main\examples\issp\data\data_clean.csv"

df = pd.read_csv(DATA_PATH, low_memory=False)
df['socx_oecd'] = pd.to_numeric(df['socx_oecd'], errors='coerce')

welfare_vars = ['jobs', 'healthcare', 'old_age', 'unemployed', 'income_diff', 'housing']
df['welfare_index'] = df[welfare_vars].mean(axis=1)
df['iso_country_str'] = df['iso_country'].astype(str)

analysis_df = df[['welfare_index', 'migstock', 'age', 'educ', 'female', 'employed',
                   'log_gdp', 'ginid_solt', 'wdi_unempilo', 'iso_country_str']].dropna()

model = smf.ols(
    'welfare_index ~ migstock + age + educ + female + employed + log_gdp + ginid_solt + wdi_unempilo',
    data=analysis_df
).fit(cov_type='cluster', cov_kwds={'groups': analysis_df['iso_country_str']})

coef = model.params['migstock']
se = model.bse['migstock']
pval = model.pvalues['migstock']
ci_low = coef - 1.96 * se
ci_high = coef + 1.96 * se

ame = -coef
ame_se = se
ame_ci_low = -ci_high
ame_ci_high = -ci_low

print(f"N observations: {int(model.nobs)}")
print(f"AME (per 1 pp increase in immigrant share): {ame:.6f}")
print(f"Standard Error: {ame_se:.6f}")
print(f"P-value: {pval:.6f}")
print(f"95% CI: [{ame_ci_low:.6f}, {ame_ci_high:.6f}]")
print()
print("Interpretation: A 1 percentage point increase in the immigrant share of the")
print("population is associated with a change of {:.4f} (95% CI: [{:.4f}, {:.4f}])".format(
    ame, ame_ci_low, ame_ci_high))
print("in the probability of supporting government welfare provision.")
print("(Positive AME = more immigration -> LESS support; Negative = MORE support)")
