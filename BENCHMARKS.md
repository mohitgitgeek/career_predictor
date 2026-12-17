# Release gates — rule of three
Audience: students, graduates and early-career professionals. Outcomes must be plain language and actionable. Architecture: modular monolith, server-owned authorization, durable persistence, least privilege and testable boundaries.

## Automated engineering gates
Run Python 3.12, install requirements and pytest==8.4.2 pytest-cov==6.2.1, then:
```
python -m pytest -q -s --cov=validators --cov=payments --cov-report=term-missing --cov-fail-under=90
```
Targets: zero failures or skipped required tests, model p95 <10ms over 500 calls, 50 concurrent local assessment flows with zero errors and p95 <500ms. Local in-process tests do not measure deployed network latency. Validate JavaScript with node --check. Coverage gate currently covers payment and validation modules only; full core coverage is outstanding.

## Independent release gates (not yet satisfied)
- 90% report comprehension and median completion <=5 minutes, measured with consenting target users. Ask users to explain the recommendation, uncertainty and next action without coaching.
- Mobile viewport 360px, keyboard navigation and WCAG 2.2 AA audit with automated and manual browser tests.
- Representative independent ML dataset, provenance/consent and predefined metrics. Do not duplicate or fabricate labels to manufacture accuracy.
- Hosted 50-user load test and p95 <500ms excluding external checkout.
- Dependency and secret scanning, no unresolved critical vulnerabilities.
- Durable hosted database, payment idempotency, webhook reconciliation, verified test checkout and restart recovery.
- No production merge, live payments or deployment until gates are evidenced.

Previous CI returned failure without job records; root cause is unknown. New checks require actual execution. No performance or comprehension result is claimed by this document.

## Verified baseline
CI #16 (b2c9ffe2b2eef00da6f24193ab3f63ff7a8a154f) passed application tests, local performance/coverage gates, Chromium smoke tests and dependency audit. This is not hosted performance or ML validation. A private synthetic-data staging environment may be used to gather remaining engineering evidence; public release remains blocked.

## Model interpretation and product study
See PRODUCT_VALIDATION.md. The profile index excludes unvalidated tree-leaf confidence and missing preferences. Existing stored reports retain their earlier index. Dataset audit is read-only and does not claim independent accuracy.
