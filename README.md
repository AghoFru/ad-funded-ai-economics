# Conversational ad uplift and platform economics

## Result

In a synthetic benchmark of 3,000 generated users, a conversation-derived profile improved
policy value over behavior-only ranking in the medium, strong, and temporal outcome worlds.
For the temporal world, the T-learner gain was 0.038 units per user (paired user-bootstrap 95%
interval [0.016, 0.060]). The null world showed no gain. The three fit seeds share one generated
population, so they are not independent replications.

The benchmark's operational gate failed: medium-world X-learner retention was 69.5%, below the
70% minimum, and the profile used 64.3% of full-text payload tokens, above the 25% maximum. Thus
the measured synthetic uplift did not meet the study's deployment constraints.

The break-even analysis is scenario sensitivity, not a market forecast. After correcting the
independent-provider margin calculation, full-tier break-even probabilities were 0.42% for the
typical scenario and 0.14% for the mixed scenario. The calculation transfers synthetic capture
to assumed market lift without empirical calibration. It does not turn simulated clicks or
policy lift into dollars.

## Scope

These results establish behavior in the stated synthetic benchmark. They do not measure live ad
lift, user trust, or production performance. Conversation data and lifecycle labels are generated
and scripted. The profile-to-ranking approach also has substantial prior art, including
[Meta AI ads](https://about.fb.com/news/2025/10/improving-your-recommendations-apps-ai-meta/),
[K-DCN](https://arxiv.org/abs/2104.14899), and [Snap My AI sponsored links](https://newsroom.snap.com/evolving-my-ai-with-sponsored-links-powered-by-microsoft-advertising).

## Artifacts

- [Paper PDF](paper/output/pdf/Decoupled%20Soft-State%20Modeling%20for%20Conversational%20Ad%20Uplift%20-%20Controlled%20Causal%20Benchmarks,%20Temporal%20Supersession,%20and%20Break-Even%20Economics%20for%20Ad-Funded%20AI.pdf)
- [Paper source](paper/gsur_ad_funded_ai.tex)
- [Benchmark results](results/gsur-phase1b-3000-v1.csv)
- [Break-even results](results/measured_gsur_break_even_frontier.csv)
- [Scenario table and Monte Carlo summary](results/)
- [Figures and tables](results/gsur-paper-figures/)

Raw conversations, model call records, and potential outcomes are not included.

## Checks

With Python 3.11 and dependencies from `requirements.txt`:

```sh
python -m pytest -q tests/
python -m compileall -q experiments src tests
```

The offline tests need no model access or raw run data. Rebuilding the benchmark and derived
figures requires the Codex CLI and raw run data. The paper can be rebuilt with TeX Live from
`paper/` using `pdflatex`, `bibtex`, then two more `pdflatex` passes.
