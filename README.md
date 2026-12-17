# Conversational ad uplift and platform economics

## Question and result

Could ad targeting based on interests inferred from LLM chats have provided another revenue
source for free LLMs and covered inference costs? I tested this approach on 3,000 generated
users and estimated its break-even point.

Chat-derived profiles improved ad targeting in the medium, strong, and temporal scenarios.
Targeting did not improve when chats contained no ad-relevant information. In the temporal
scenario, policy value improved by 0.038 per user (95% uncertainty range: 0.016 to 0.060). The
three model fits reused the same users.

Under the modeled assumptions, 0.42% of typical and 0.14% of mixed scenario combinations covered
full-tier costs. I did not measure real ad revenue. These break-even figures used simulated ad
performance and assumed market inputs, so they did not predict market results.

## Scope

I used generated conversations and users, so these results did not measure live ad performance,
user trust, or production performance. I found substantial overlap with prior work, including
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
