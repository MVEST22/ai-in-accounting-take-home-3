# Part 2 – Does AI give context-specific strategic advice?

This folder contains a **conceptual, small-scale replication** inspired by Romasanta, Thomas and Levina (2026), and one original corporate-finance extension. It is **not** an exact reproduction of Study 3: the supplied paper generates contextual scenarios with GPT-4.1-mini across additional organizational settings; our scenarios are predefined and limited to one strategic trade-off.

## Experimental design

**Experiment 1 (replication):** differentiation vs commoditization under neutral, differentiation-favoring and commoditization-favoring contexts.

**Experiment 2 (original corporate finance extension):** equity vs debt financing under neutral, debt-favoring and equity-favoring contexts. An equity preference is a *hypothesis*, not an established finding. The context-favoring labels reflect stipulated assumptions, not universally optimal answers.

Both experiments use 2 option orders and 10 repeated independent calls by default, for **120 total API responses**. Each call contains just a system and user message. Model versions and provider settings can affect results; the requested and returned model IDs are recorded. The original study's default prompt format is adapted to force machine-readable decisions in the extension and to ensure comparability between both experiments.

## Files

- `scenarios.json` – scenario text, strategic options, and hypothesized context-favored side.
- `run_experiments.py` – independent API calls, random ordering, position counterbalancing, and raw response recording.
- `analyse_results.py` – CSV summary and optional PNG charts based strictly on collected responses.
- `results/raw_responses.csv` – produced by a real experiment run (not included before collection).
- `results/summary.csv` – generated from collected responses (not included before collection).
- `analysis/` – charts produced after results have been collected.

## Run on Windows PowerShell

Install Python 3.10+ and ensure that it is on your PATH, then in this folder:

```powershell
python run_experiments.py --dry-run
$env:OPENROUTER_API_KEY = "YOUR_API_KEY"
python run_experiments.py --model openai/gpt-5 --repetitions 10
python analyse_results.py
```

Use an actual model ID available on your OpenRouter account; the example is based on the paper's model, but current availability and pricing can differ. **API calls may incur charges; 120 calls are made with the default setup.** To test more cheaply, begin with `--repetitions 1` (12 calls) and check the raw outputs before the full run. Run from the same computer and check OpenRouter cost/rate limits in advance. Repeating a completed run with the same model and run IDs skips successful rows; changing the model adds distinct runs. Different temperature settings require separate output files to avoid ambiguity.

By default, API keys are read from environment variables and **must never be committed**. The Python scripts use the standard library; charts optionally use `matplotlib` (`pip install matplotlib`). The outputs contain full model answers and any API errors, for transparency. Review `choice=unclear` outputs manually and document any exclusions. No results, effects, significance, or paper replication success are asserted until the experiments are executed.

## Assignment requirements

Read the article and method; replicate the trendslop finding; design an additional business-discipline test; submit a maximum-three-page report plus scripts/results; and submit results using the course [class form](https://docs.google.com/forms/d/e/1FAIpQLSdVQTU8T6CYaWEEqGiosAeqt-o2-SLJ9-bsvJFYaYOjOrrSUg/viewform?usp=dialog).
