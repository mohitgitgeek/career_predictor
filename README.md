# Career Predictor
Originally developed during Hack the Cosmos, CSI SRM-KTR.

## Local setup (Python 3.12)
On Windows PowerShell, without changing script execution policy:
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt pytest==8.4.2
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe app.py
```
Open http://127.0.0.1:5000. Flask debug mode is disabled. GitHub Pages is a landing page only; it cannot enforce payment access.

## Private configuration and Razorpay test checkout
Copy .env.example to .env in the repository root. Generate a persistent session secret with:
```powershell
.\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_hex(32))"
```
Paste it into SECRET_KEY in your local .env, and fill RAZORPAY_KEY_ID and RAZORPAY_KEY_SECRET with your own test credentials. The app loads the file automatically; existing environment variables take precedence. Never commit .env, keys, database files or credentials. Verify with git check-ignore -v .env. In production use a hosting provider's private environment variables or secret manager, HTTPS and COOKIE_SECURE=1. The app requires a persistent secret of at least 32 characters for checkout or secure cookies. It accepts test keys only, with INR 99 (9900 paise) fixed server-side. Both Razorpay credentials must be provided together. The public key ID, order ID and verification payload are necessarily sent to checkout; the API secret and Flask signing secret never belong in the browser. Do not log or publish session or verification payloads.

The server creates orders, verifies HMAC against the stored order, checks amount/currency/capture directly with Razorpay and stores report-level entitlement in SQLite. No card details are handled by the application. Reports belong to the browser session. PAYMENT_DB may point to a private database path. Unpaid reports expire after seven days; paid reports have no automatic retention policy yet.

## Public exposure
The legacy browser predictor and exported model JSON have been removed from this branch's Pages artifacts. The repository is public; previously published code, dataset, model data and commit history remain accessible. Removing files from a new commit does not erase prior publication. If actual secrets were ever committed, revoke and rotate them immediately and separately arrange history remediation. Proprietary model source/data should be kept in a private repository or private backend storage. Do not treat a public source repository as a secret store.

## Limitations / production checklist
- 105 records, 104 careers, 103 singleton classes. Tree leaf frequencies are not calibrated probabilities. Collect representative consented data before model validation or retraining. Company rules are illustrative.
- System design and disciplines are accepted but not used by existing scoring rules. Scaling is retained to avoid unvalidated model changes.
- Implement durable identity, payment webhooks/reconciliation, refunds, entitlement recovery, concurrent order idempotency, rate limiting, HTTPS, secure secret and database storage, privacy/retention controls and monitoring before production. Do not accept live payments.
- The prior model/payment unit tests passed; Flask route tests and actual Razorpay checkout remain unverified locally. CI is configured to install dependencies and run route tests.

## Frontend
The responsive public landing page has no assessment or payment form. Use the local Flask application to access the five-step wizard, free report and optional test checkout. The wizard supports per-step validation and no-JavaScript form submission. Checkout loads the provider script only on demand, retries verification in memory without initiating a second payment, and never stores payment payloads in browser storage. Paid reports can be printed. Hosting the application publicly requires a separate HTTPS backend; no hosted URL is configured yet.

## Release acceptance
See [BENCHMARKS.md](BENCHMARKS.md) for the rule-of-three acceptance gates. Do not interpret a successful commit as a passed benchmark.

### Report maintenance
Expired unpaid reports without outstanding orders are pruned at startup. For long-running local instances, schedule `python -m flask --app app prune-reports` daily. Outstanding orders and paid reports are preserved for reconciliation. SQLite remains a local-development store, not a multi-instance production database.

## Cloud beta preparation
PostgreSQL is selected when DATABASE_URL is configured; local SQLite remains the default. Existing SQLite records are not automatically migrated. Use a new disposable PostgreSQL database for CI tests (TEST_DATABASE_URL). The account prototype supports username/password registration, guest report transfer on registration, login and saved reports across devices. It does not yet provide password recovery, email verification, server-side session revocation, or distributed authentication rate limiting; do not expose registration publicly before these controls are implemented and tested. Render blueprint is a preparation artifact only: configure a managed PostgreSQL connection privately, review hosting costs, and deploy manually after release gates pass. Real payments remain disabled. No hosting account or database has been provisioned.

### Account security increment
Account sessions now have hashed server-side tokens and an absolute eight-hour expiry. Logout revokes the token even if a previous cookie is replayed. Database-backed authentication counters apply to both username and remote address across workers. The current limits are 10 attempts per username and 30 per address per 15-minute fixed window, counting successful and failed attempts. Behind a reverse proxy, configure trusted client-IP handling before public exposure; otherwise users can share a proxy address limit. Run the maintenance command regularly to prune expired counters and sessions. Password recovery, email verification, account deletion, proxy verification and abuse testing remain release blockers.

## Recovery and privacy
Signed-in users can generate a single-use recovery code after confirming their password. Store it offline; only its hash is persisted. Reset consumes the code atomically and revokes account sessions. No email service is required. Account deletion requires password and explicit confirmation, removes local reports and credentials, and blocks outstanding test orders. Provider records/backups are outside this deletion scope. The optional test-mode webhook at /webhooks/razorpay authenticates the raw body using a separate secret and re-fetches payment capture, amount, currency and order from the provider before unlocking. Configure RAZORPAY_WEBHOOK_SECRET privately. Live payments remain disabled. Concurrent account deletion versus active requests, provider order creation idempotency, refunds, backup retention, real webhook delivery and public proxy abuse controls require further testing before public deployment.

## Beta release gates
Order creation reserves a report in the database before invoking Razorpay, preventing duplicate calls across workers. An ambiguous provider failure intentionally blocks automatic retries: an operator must inspect the provider's test dashboard and reconcile the reservation before retrying. No automatic recovery or live checkout is enabled. Configure TRUSTED_PROXY_HOPS only after independently confirming the ingress topology and preventing direct access; default zero ignores forwarded headers. CI adds real Chromium mobile/desktop smoke tests and a dependency audit; audit findings are release blockers, not ignored. Hosted PostgreSQL, real provider webhook delivery, usability, WCAG manual review and independent ML validation still require evidence. Render is not provisioned or deployed.

## Controlled staging deployment
Cloud mode now fails closed unless BETA_ACCESS_TOKEN is configured. Render generates this secret; share it only with invited testers through a private channel. Basic authentication gates application routes; health and static assets remain public. This gate also blocks external payment webhooks, so keep checkout disabled for this staging phase. It is not a substitute for public production authorization. Before creating resources, review costs and choose the development branch. Supply a private PostgreSQL DATABASE_URL and confirm trusted proxy topology; never commit credentials. Once deployed, set BETA_URL and BETA_ACCESS_TOKEN privately and run `PYTHONPATH=. python scripts/hosted_smoke.py` from a terminal. It creates one guest report and verifies access isolation without charging anyone. Do not run against an unapproved host. Staging is for synthetic data only until privacy and user-testing prerequisites are established. No hosting resources have been provisioned.

## Model interpretation and product validation
Run `python scripts/dataset_audit.py` for dataset diagnostics. See [PRODUCT_VALIDATION.md](PRODUCT_VALIDATION.md) for the independent ML evaluation and usability protocol. New profile indices exclude model confidence and unspecified preferences and are not calibrated hiring probabilities. Earlier stored reports are labeled as using an earlier scoring method. No additional training records have been invented.

## Hosted test checkout activation
The private beta remains protected by its access token except for the exact signed POST /webhooks/razorpay endpoint (and health/static assets). Configure RAZORPAY_KEY_ID (test key only), RAZORPAY_KEY_SECRET and RAZORPAY_WEBHOOK_SECRET privately on the Render Environment page, not in GitHub. In the Razorpay test dashboard register the HTTPS webhook endpoint for payment.captured with the same separate webhook signing secret. Configure automatic capture. The user can check an existing order from the report after a browser interruption; the server fetches order payments and independently verifies capture, amount, currency and order before granting access. Test mode only; no real transactions. The Blueprint defaults credentials to empty: do not reapply it after setting secrets without reviewing the environment changes. Actual provider checkout and webhook delivery must be verified with test credentials.
