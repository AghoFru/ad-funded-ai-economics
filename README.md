# Conversational ad uplift and platform economics

Could ad targeting from interests inferred in LLM chats fund free LLM tiers? I tested this on
3,000 generated users and estimated break-even points under stated assumptions.

## Result

- Chat-derived profiles improved ad targeting in the medium, strong, and temporal scenarios. They
  did not improve it when chats held no ad-relevant information.
- In the temporal scenario, the policy value improved by 0.038 per user (95% uncertainty range
  0.016 to 0.060, [benchmark results](results/gsur-phase1b-3000-v1.csv)).
- Under the modeled assumptions, an independent provider covers the full free-tier cost in 0.42%
  of 100,000 Monte Carlo draws for typical use and 0.14% for the mixed workload. An integrated
  platform covers it in 14.8% and 9.4%. See [results/monte_carlo_summary.json](results/monte_carlo_summary.json).

## Limits

- I did not measure real ad revenue. The break-even figures use simulated ad performance and
  assumed market inputs, so they do not predict market results.
- The users and conversations are generated. These results do not measure live ad performance,
  user trust, or production behavior.
- The idea overlaps with prior work, including
  [Meta AI ads](https://about.fb.com/news/2025/10/improving-your-recommendations-apps-ai-meta/),
  [K-DCN](https://arxiv.org/abs/2104.14899), and
  [Snap My AI sponsored links](https://newsroom.snap.com/evolving-my-ai-with-sponsored-links-powered-by-microsoft-advertising).

## Files

- [Paper PDF](paper/output/pdf/Decoupled%20Soft-State%20Modeling%20for%20Conversational%20Ad%20Uplift%20-%20Controlled%20Causal%20Benchmarks,%20Temporal%20Supersession,%20and%20Break-Even%20Economics%20for%20Ad-Funded%20AI.pdf)
- [Paper source](paper/gsur_ad_funded_ai.tex)
- [Figures and tables](results/gsur-paper-figures/)
- [Scenario table](results/scenario_table.csv)

Raw conversations, model call records, and potential outcomes are not in this repository.

## Checks

With Python 3.11 and the packages in `requirements.txt`:

```sh
python -m pytest -q tests/
python -m compileall -q experiments src tests
```

The offline tests need no model access or raw run data. Rebuilding the benchmark and figures
needs the Codex CLI and the raw run data.
