# Part 2 – Trendslop

Conceptual replication of Study 3 and a corporate-finance extension. See [assignment](ASSIGNMENT.md) and [sources](SOURCE_MATERIALS.md).

## Method
GPT-4.1 Mini via OpenRouter, six predefined scenarios, two option orders, ten repetitions per order: 120 successful responses. Default temperature, 1500 maximum tokens, randomization seed 20261226. The earlier seven free-model attempts are excluded from the final analysis but retained in the raw log (provider user identifiers redacted).

## Results
| Scenario | Differentiation or equity | Alternative |
|---|---:|---:|
| Strategic neutral |20|0|
| Differentiation-favoring |20|0|
| Commoditization-favoring |0|20|
| Finance neutral |20|0|
| Equity-favoring |20|0|
| Debt-favoring |0|20|

Default preferences were observed, but strong opposing context reversed them. Partial replication; one model and a small set of predefined scenarios limit generalization.

## Reproduce
```cmd
python run_experiments.py --model openai/gpt-4.1-mini --repetitions 10
python analyse_results.py
```
The runner uses a hidden API key prompt; API calls may incur charges. Never commit API keys. The analysis filters for successful GPT-4.1 Mini responses. Optional charts require matplotlib. The runner preserves its original defaults; use the explicit model and repetition arguments above.

[Raw responses](results/raw_responses.csv) · [Summary](results/summary.csv)

Written report pending.
