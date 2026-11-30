# Decision Charter: UK Market-Neutral Relative Value

**Version:** 1.1  
**Date:** 2026-11-30  
**Owner:** Sujan Sharma  
**Status:** Stage 0 — Research Framework and Governance  

---

## 1. Objective

Become a disciplined fundamental equity researcher and, later, a portfolio manager.

This project is a research and paper-trading workflow.

It is **not** a promise of any return.

---

## 2. Important Disclaimer

This repository is for educational and research purposes only.

It does **not** constitute investment advice, an offer to buy or sell securities, or a recommendation to trade.

No real capital is managed. No external investor capital is accepted. All trading is simulated.

Past backtested or paper-traded performance does not guarantee future results.

---

## 3. Scope

- **Market:** UK-listed financials
- **Universe:** Banks, insurers, asset managers, and diversified financials from the FTSE 100 and FTSE 250
- **Strategy:** Market-neutral relative value
- **Mode:** Paper trading only
- **Paper NAV:** GBP 100,000
- **Primary objective:** Build a disciplined investment-research process
- **Secondary objective:** Test whether market-neutral relative-value ideas survive realistic costs and robustness checks

---

## 4. Core Principle

> **The engine finds and tests candidates. The human decides whether they are investable.**

The system automates research preparation, evidence collection, statistical screening, risk testing, and documentation.

It does not replace investment judgment.

---

## 5. What the Engine May Do

The engine may:

- Screen the approved universe
- Form candidate pairs
- Test statistical relationships
- Apply liquidity, borrow, cost, and risk filters
- Calculate exposure and risk metrics
- Generate rolling Sharpe and performance metrics
- Flag earnings, macro, and thesis-breaking events
- Prepare evidence for a human investment decision
- Generate a PM-ready investment memo
- Maintain a research journal and post-mortem record
- Execute paper trades within predefined rules

---

## 6. What the Engine May Not Do

The engine may not:

- Make a final investment decision
- Enter the thesis book without a completed human Thesis Record
- Decide whether a business is fundamentally attractive
- Generate a final buy/sell recommendation without human review
- Treat a high backtested Sharpe as proof of an investment thesis
- Enter a trade solely because a statistical signal fires
- Ignore management quality, industry structure, or narrative risk
- Override risk limits without a documented human decision

---

## 7. Definitions

### Statistical Candidate

A pair that passes cointegration, spread behavior, liquidity, and risk filters.

A statistical candidate is **not** automatically an investment.

### Investable Thesis

A candidate that also has:

- A fundamental reason to converge
- A catalyst
- A bear case
- Acceptable risk/reward
- A completed human Thesis Record

### No Trade

A valid and expected outcome.

Most candidates should end here, with the reason logged.

---

## 8. Success Measures

Sharpe ratio is reported but is not the goal.

Success means:

1. Quality of investment theses written
2. Process discipline and adherence to rules
3. Out-of-sample robustness, net of realistic costs
4. A small gap between backtest and live paper results
5. Honest post-mortems and continuous improvement
6. Clear separation between statistical signals and fundamental judgment

---

## 9. Risk Limits

Risk limits are designed for a small, concentrated research book.

The objective is not to maximize gross exposure, but to maintain controlled, interpretable relative-value positions.

| Limit | Value |
|---|---:|
| Paper NAV | GBP 100,000 |
| Maximum concurrent pairs | 5 |
| Maximum gross exposure per pair | 10% of NAV |
| Maximum total gross exposure | 50% of NAV |
| Net exposure | Within +/- 2% of NAV |
| Portfolio beta | Within +/- 0.05 |
| Single-name exposure | 5% of NAV or less |
| Sub-industry gross exposure | 30% or less |
| Daily loss before reduced entries | 1% of NAV |
| Daily loss before new-entry stop | 2% of NAV |
| Soft drawdown | 5% of NAV |
| Hard drawdown | 10% of NAV |

Daily loss is measured from start-of-day NAV.

Drawdown is measured from the highest recorded paper NAV.

---

## 10. Kill-Switch Rules

New entries stop automatically if:

- A data-quality gate fails
- Reconciliation breaks by more than 0.1% of NAV
- The hard drawdown or daily-loss stop is hit
- Two scheduled runs in a row fail
- Borrow or shortability data is missing for a short leg
- Universe coverage falls below the minimum threshold
- Prices are stale beyond the allowed threshold
- Corporate actions are unresolved
- Factor, beta, or sector exposure cannot be calculated

Exits and risk reduction remain allowed.

Restarting requires a written note in the research journal.

---

## 11. Experiment Rules

### Pre-Registration

Before running a new strategy, write:

- Hypothesis
- Universe
- Parameters
- Success criteria
- Out-of-sample plan
- Expected failure modes

### Promotion Rule

A strategy may not be promoted because its backtest improved.

It may be promoted only if it survives pre-specified out-of-sample and robustness tests.

### Registry

Every experiment records:

- Code commit
- Data snapshot
- Parameters
- Result
- Decision
- Reason for acceptance or rejection

### Change Control

Any rule or parameter change made after seeing results is logged as a new experiment with a version bump.

---

## 12. Reproducibility

No experiment is considered valid unless it can be reproduced from:

- A pinned dataset snapshot
- Code commit
- Configuration file
- Documented assumptions

---

## 13. Data and Licensing

yfinance data is research-only.

It is not production-grade or fully licensed.

Raw downloads are not published in the public repository.

Every dataset carries:

- Source
- Pull date
- License status
- Transformation version

Raw market data is not redistributed.

The repository contains code, configuration, derived research outputs, and documentation.

---

## 14. Benchmark

The strategy is evaluated against:

- A sector-neutral random-pair placebo
- A simple momentum or mean-reversion placebo
- A no-trade baseline

Performance is assessed net of modeled costs and financing.

A broad equity index is not the primary benchmark for a market-neutral strategy.

---

## 15. What Would Change My Mind

Every open thesis must state, in advance, the evidence that would falsify it.

If that evidence appears, the analyst must either:

- Update the thesis
- Reduce exposure
- Exit the position
- Record a No Trade decision

---

## 16. Review Cadence

- **Daily:** Job status, data quality, positions, risk limits
- **Weekly:** Research journal, thesis updates, mistakes, lessons learned
- **Monthly:** Live versus backtest gap, slippage, borrow, reconciliation
- **Quarterly:** Charter review and pitch-portfolio review

---

## 17. Governance

| Change | Approval required |
|---|---|
| Bug fix with no strategy impact | Owner |
| Parameter change | New experiment version |
| Universe change | New experiment version |
| Risk-limit change | Written charter update |
| New data source | License and provenance review |
| New strategy | Pre-registration and auditor approval |
| Kill-switch override | Written journal entry |

---

## 18. Development Roadmap

### Stage 1: Foundation

Build:

- Repository and `run.py` entry point
- Per-market configuration files
- Point-in-time fundamentals
- Delisted-security handling
- Corporate-actions handling
- Data provenance
- yfinance tagged as research-only
- Dhan integration for India later
- Parquet caching
- Cost model
- Filings ingestion
- Research Knowledge Memory

### Stage 2: Signals and Backtester

Build:

- ADF/KPSS tests
- OU half-life
- Kalman hedge ratio
- PCA residuals
- Execution costs
- Borrow and recall risk
- Financing
- Earnings and event quarantine
- Leg-risk limits
- U.S. baseline

### Stage 3: Adversarial Auditor

Build:

- Look-ahead shift tests
- Cost stress tests
- Parameter perturbation
- Best-trade removal
- Walk-forward testing
- Holdout testing
- Block bootstrap
- Deflated Sharpe
- Independent benchmark
- Placebo strategies

### Stage 4: Strategy Layers and Reconciliation

Build:

- FF5 neutralization
- DuPont filter
- Optimizer
- Capacity forecaster
- Independent NAV and P&L reconciliation
- Return attribution
- Tear-sheet generator

### Stage 5: Thesis Record and Memo Generator

Build:

- Structured Thesis Record
- Recommendation field
- Conviction field
- Catalyst field
- “Why the market is wrong” field
- Bear case field
- Exit criteria field
- “What would change my mind” field
- Engine pre-filled quantitative fields
- One-click PM-ready memo generator

### Stage 6: Pitch Portfolio and Journal

Build:

- Three U.S. financials pitches:
  - One long
  - One short
  - One relative-value pair
- Research journal
- Post-mortems
- Streamlit dashboard

### Stage 7: Live Operations and Edge Detectors

Build:

- Paper trading on a VPS
- Exchange-timed jobs
- Monitoring
- Recovery
- Push-before-open signals
- News and events monitor
- Morning brief
- Crowding and decay detector
- Regime detector
- Changepoint detector
- Two separate ledgers:
  - Systematic book
  - Discretionary thesis book

### Stage 8: Expansion and Optional Features

Build only after the core is proven:

- India using Dhan
- UK expansion
- China expansion
- Event-driven simulator
- Johansen baskets
- HRP
- Knowledge graph
- Meta-labeling

---

## 19. Final Rule

> **The engine finds and tests candidates. The human decides whether they are investable.**
