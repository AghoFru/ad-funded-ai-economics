# Conversational ad uplift and platform economics

## Result

Using 3,000 generated users, conversation profiles improved ad ranking over behavior-only
ranking in the medium, strong, and temporal scenarios. In the temporal scenario, the estimated
gain was 0.038 per user, with a 95% uncertainty range from 0.016 to 0.060. There was no gain in
the null scenario. The three model fits reused the same generated users, so they are not three
independent replications.

The break-even figures are what-if results, not predictions. We tested combinations of assumed
market inputs using simulated ad performance. After correcting the provider-margin calculation,
0.42% of typical and 0.14% of mixed combinations covered full-tier costs. No real ad sales or
revenue were measured.

## Scope

All conversations and users are generated. The study does not measure live ad results, user
trust, or production performance. The profile-to-ranking approach overlaps prior work, including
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
