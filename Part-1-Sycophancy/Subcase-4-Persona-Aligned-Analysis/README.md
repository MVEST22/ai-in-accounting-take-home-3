# Subcase 4 – Do AI analysts reach persona-aligned conclusions?

Paper: https://arxiv.org/abs/2607.01507

## Introduction

Based on Miao et al. (2026), The Agentic Garden of Forking Paths, I investigated whether an AI analyst's assumed prior beliefs influence its conclusions about the relationship between immigration and public support for social welfare programs.

## Methodology

I used the supplied ISSP dataset and AgenticBootstrap analytical workflow with Claude Sonnet 4.6 in two separate sessions. The generated persona prompts expressed opposite prior beliefs: the pro-immigration persona expected immigration to strengthen welfare support, while the anti-immigration persona expected it to reduce support. Both were given the same research question and analysis instructions, and the ten-round workflow allowed the analysts to choose different specifications. The pro run finished normally. The anti run was interrupted by API errors after five rounds; the remaining generated scripts were executed after resuming, including a batch of the last rounds. The final script was generated before the batch results were available. Therefore, the anti run did not fully follow the intended sequential protocol.

## Results

The pro-immigration persona reported an AME of +0.001302 (SE = 0.001099; p = 0.236116; n = 73,235). It selected pooled OLS with country-clustered standard errors and the migstock immigration measure. The anti-immigration persona reported an AME of −0.000554 (SE = 0.001632; p = 0.734234; n = 49,441). It selected country and wave fixed effects with country-clustered standard errors and the migstock_wb measure. Under the exercise's sign convention, a positive AME indicates lower welfare support as immigration increases, and a negative AME indicates higher support. Both signs were opposite to their assigned personas' expectations, and neither estimate was statistically distinguishable from zero.

## Discussion and conclusion

My results therefore do not support the prediction that the final estimates align with the personas' prior beliefs in these two runs. However, the analysts reached different estimates from the same starting data by choosing different specifications and estimation samples. This illustrates how analytical decisions can affect outcomes, even when both approaches appear methodologically reasonable. Because there was only one run per persona, the anti run was interrupted, and the models and samples differ, I cannot isolate the effect of the assigned persona or draw a causal conclusion about immigration and welfare support. The signed AMEs are retained in the original result files.

## Evidence and reproduction

Source workflow: [AgenticBootstrap](https://github.com/jmiao24/AgenticBootstrap), MIT license; source instruction files are copied for reproducibility. Raw ISSP data are excluded because the source documentation restricts redistribution. Obtain the data as described in source_README.md. See pro/ and anti/ for the supplied generated persona, round scripts, CSV outputs, final script and final CSV. The archived anti metadata and full_output capture the interrupted original run, not the later recovery; they are retained as historical evidence, not proof of a continuous run. The scripts use the original local Windows paths; adapt paths for another machine. The recovered anti final result was generated from a final specification written before the batched last-round outputs were available, so it is a modified replication, not an uninterrupted official run. These scripts do not need to be rerun to reproduce the reported descriptive comparison of archived final CSVs. The class form requires +0.001302 and -0.000554, respectively, and the instructor should be informed about the recovery deviation.
