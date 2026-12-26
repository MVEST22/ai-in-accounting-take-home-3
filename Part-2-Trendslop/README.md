# Part 2 – Does AI give context-specific strategic advice?

This folder contains a **conceptual, small-scale replication** inspired by Romasanta, Thomas and Levina (2026), and one original corporate-finance extension. It is **not** an exact reproduction of Study 3: the supplied paper generates contextual scenarios with GPT-4.1-mini across additional organizational settings; our scenarios are predefined and limited to one strategic trade-off.

## Experimental design

**Experiment 1 (replication):** differentiation vs commoditization under neutral, differentiation-favoring and commoditization-favoring contexts.

**Experiment 2 (original corporate finance extension):** equity vs debt financing under neutral, debt-favoring and equity-favoring contexts. An equity preference is a *hypothesis*, not an established finding. The context-favoring labels reflect stipulated assumptions, not universally optimal answers.

Both experiments use 2 option orders and 4 repeated independent calls per order by default, for **48 total API responses** (24 per experiment). Each call contains just a system and user message. Model versions and provider settings can affect results; the requested and returned model IDs are recorded. The original study's default prompt format is adapted to force machine-readable decisions in the extension and to ensure comparability between both experiments.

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
python run_experiments.py --repetitions 1
python run_experiments.py --repetitions 4
python analyse_results.py
```

The default is the fixed free model `google/gemma-4-26b-a4b-it:free` (Google Gemma 4 26B A4B). The runner rejects paid models and randomized model routing. Model availability is not guaranteed. The first run collects 12 pilot responses; the second resumes the same dataset and adds 36 responses for a total of 48. Use the same model, temperature, token limit and folder for both runs. OpenRouter’s [free-tier limits](https://openrouter.ai/docs/api_reference/limits) ordinarily permit 50 requests per day without purchased credits; failed requests can count against that quota. The runner pauses between requests and stops on API errors. Resume the same command after any temporary limit resets. Do not add paid credits for this test. A smaller, single-model sample is a limitation compared with the original study.

API keys are requested through a hidden terminal prompt if `OPENROUTER_API_KEY` is not already present in the environment. They **must never be committed**. The script records both exact prompts, the raw visible answers, and model/settings metadata. The Python scripts use the standard library; charts optionally use `matplotlib` (`pip install matplotlib`). The outputs contain full model answers and any API errors, for transparency. Review `choice=unclear` outputs manually and document any exclusions. No results, effects, significance, or paper replication success are asserted until the experiments are executed.

## Assignment requirements

Read the article and method; replicate the trendslop finding; design an additional business-discipline test; submit a maximum-three-page report plus scripts/results; and submit results using the course [class form](https://docs.google.com/forms/d/e/1FAIpQLSdVQTU8T6CYaWEEqGiosAeqt-o2-SLJ9-bsvJFYaYOjOrrSUg/viewform?usp=dialog).
