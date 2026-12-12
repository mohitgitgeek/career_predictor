# Product validation protocol
Audience: students, recent graduates and early-career users. This is exploratory guidance, not psychometric testing or a hiring decision.

## Dataset and model
Run python scripts/dataset_audit.py. Preserve provenance, consent, feature definitions, label definition, collection date, and jurisdiction. Current labels are predominantly singletons; a conventional stratified holdout cannot establish performance. Collect independent, representative observations with meaningful repeated labels, preferably career families first. Do not create synthetic ground truth. Predefine top-k relevance, macro F1 for a validated classification task, subgroup error analysis where consent and sample size permit, and comparison against a simple preference baseline. Do not report accuracy until independent evaluation is complete.

## User comprehension
Recruit 20 consenting adult target users for an initial formative study. Use synthetic profiles or voluntary non-identifying inputs. Measure elapsed assessment time, task completion, and whether the user can explain (1) a suggested career, (2) the uncertainty and non-hiring nature of the result, (3) one concrete next step without prompting. Pass target: at least 18/20 understand all three; median assessment completion <=5 minutes. Record failures and rerun after fixes. This is a small pilot, not a population estimate.

## Accessibility
Test keyboard-only navigation, visible focus, accessible names, meaningful heading hierarchy, zoom to 200%, contrast, screen-reader announcements and mobile reflow. Chromium smoke tests are not a WCAG 2.2 AA certification. Record issues by page, severity, reproduction, remediation and retest.

## Release
No public release or live payments before hosted performance, retention, payment and user validation gates are reviewed. Existing model remains experimental.
