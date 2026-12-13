# Conversational ad uplift and free AI economics

This study asks whether a turn-updated soft state from assistant conversations can improve
synthetic ad uplift ranking over behavior-only, shuffled-state, static-fact, and full-text
comparators, and how token costs compare with stated break-even scenarios.

## Measured synthetic result

The Phase 1B benchmark used 3,000 generated conversations, split by user into 1,500 training,
500 validation, and 1,000 test users, with 48 ads and five outcome worlds. In the temporal
world, the GS-UR T-learner gained 0.038 policy-value units per user over behavior-only
(paired user-bootstrap 95% interval [0.016, 0.060]). Its synthetic oracle-capture ratio was
66.3%, and its full-text retention ratio was 78.6%.

The strict operational stop gate failed. Medium-world X-learner full-text retention was
69.5%, below the 70% minimum. GS-UR used 64.3% of the full-text payload tokens, above the
25% maximum. All 8,658 call units completed with zero dropped or truncated units, after
1,556 malformed attempts. The benchmark has one generated user population. The three model
fit seeds are not independent replications.

The corrected pre-launch sizing analysis applies the declared contribution margin to both
integrated and independent-provider contribution. Its independent full-tier break-even
probabilities are 0.42% typical and 0.14% mixed. The integrated probabilities are 14.8%
typical and 9.4% mixed. These are conditional sensitivity results over uniform analyst-stated
ranges. They are not empirical priors or market forecasts. The synthetic capture ratio is
transferred to assumed market lift without empirical calibration. No synthetic clicks or
policy lift are converted to dollars.

## Claims and limits

Allowed claims are limited to the saved synthetic comparisons, scripted temporal transitions,
measured token accounting, failed operational stop gate, and break-even thresholds under the
stated assumptions.

Do not claim real-world or human-validated ad lift, user trust or neutrality effects,
production readiness, a novel general architecture, causal market economics, or probabilities
that predict live outcomes. Conversations and lifecycle labels are synthetic and scripted.
The Monte Carlo sizing is prior-based sensitivity analysis, not an empirical prior. The
architecture is not claimed as novel. Meta AI ads, K-DCN, Snap My AI, Meta GEM and LoopFM,
and other work establish substantial overlap in the product direction and representation to
ranking patterns. See the cited prior work in the
[paper](paper/output/pdf/Decoupled%20Soft-State%20Modeling%20for%20Conversational%20Ad%20Uplift%20-%20Controlled%20Causal%20Benchmarks,%20Temporal%20Supersession,%20and%20Break-Even%20Economics%20for%20Ad-Funded%20AI.pdf).

## Artifacts

- [Paper source](paper/gsur_ad_funded_ai.tex) and [bibliography](paper/gsur_ad_funded_ai.bib)
- [Rendered paper](paper/output/pdf/Decoupled%20Soft-State%20Modeling%20for%20Conversational%20Ad%20Uplift%20-%20Controlled%20Causal%20Benchmarks,%20Temporal%20Supersession,%20and%20Break-Even%20Economics%20for%20Ad-Funded%20AI.pdf)
- [Phase 1B derived results](results/gsur-phase1b-3000-v1.csv)
- [Measured break-even frontier](results/measured_gsur_break_even_frontier.csv)
- [Corrected scenario table](results/scenario_table.csv) and [Monte Carlo summary](results/monte_carlo_summary.json)
- [Figures and generated tables](results/gsur-paper-figures/)

Raw conversations, call records, potential outcomes, and other run data are not distributed.
The included figures, tables, and summary files are the derived evidence for the reported
results.

## Checks and reproduction

Use Python 3.11. Install the pinned Python dependencies and run the offline tests:

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q tests/
python -m compileall -q experiments src tests
```

A full pipeline rerun requires the Codex CLI and its configured model access. It regenerates
synthetic conversations and raw run data, which are intentionally not included here:

```sh
python -m experiments.run_gsur_phase1b --workers 32 --hard-cap-seconds 57600
python experiments/free_ai_economics.py \
  --output runs/free-ai-economics-gsur-phase1b-v2 \
  --gsur-manifest runs/gsur-phase1b-3000-v1/manifest.json
python experiments/prelaunch_stakeholder_sizing.py \
  --output runs/prelaunch-stakeholder-sizing-reproduction-01
python experiments/build_gsur_paper_figures.py
```

The figure builder and stakeholder sizing script read raw saved run data. This export does
not contain that data, so those commands require a completed pipeline run. Compile the paper
from this directory with a TeX Live installation:

```sh
cd paper
mkdir -p .build/gsur-ad-funded-ai
pdflatex -interaction=nonstopmode -halt-on-error \
  -output-directory=.build/gsur-ad-funded-ai gsur_ad_funded_ai.tex
(cd .build/gsur-ad-funded-ai && BIBINPUTS=../..: bibtex gsur_ad_funded_ai)
pdflatex -interaction=nonstopmode -halt-on-error \
  -output-directory=.build/gsur-ad-funded-ai gsur_ad_funded_ai.tex
pdflatex -interaction=nonstopmode -halt-on-error \
  -output-directory=.build/gsur-ad-funded-ai gsur_ad_funded_ai.tex
```

The offline tests do not call models or need raw run data. The raw-run figure-builder
integration test is not part of the standalone test suite because its inputs are excluded.
