# Deviations from the reference lab

## What changed and why

| Aspect | Reference repo | This lab |
|---|---|---|
| Dataset | `make_regression` (synthetic) | `load_diabetes` (real clinical data, bundled with sklearn) |
| Model | one `LinearRegression` | 16-run sweep: OLS + Ridge/Lasso/ElasticNet x 5 alphas |
| Log payload | prose sentences | prose envelope + `key=value` pairs |
| Filter chain | `grok` -> `mutate rename` | `grok` -> `kv` -> `mutate convert` -> `date` |
| Index | `logstash-training` | `lr-sweep` |
| ES connection | `http://`, security disabled | `https://` with CA verification, security left ON |
| Dashboard | log-level pie chart | 5 Lens panels on numeric metrics, built via API |

**Why `kv`:** the script logs `key=value` pairs, so one `kv` filter parses every
line shape. A new metric needs no Logstash change. Grok only strips the
`timestamp - LEVEL -` envelope into `payload`; `kv` splits `payload`.

## Bugs in the reference `logstash.conf` (not reintroduced)

1. `codec => "json"` on a plain-text log: every line gets `_jsonparsefailure`. Removed.
2. `GREEDYDATA:message` without `overwrite` turns `message` into an array. Captured into `payload` instead.
3. No `date` filter: `@timestamp` = ingest time, every event at "now". Added
   `date { match => ["log_timestamp", "yyyy-MM-dd HH:mm:ss,SSS"] }` (Python uses a comma before ms).

## Things found while running it on this machine

- **`kv` outputs strings.** Without `mutate convert`, `rmse` maps as `text` and cannot be charted.
  Verified: `rmse`, `alpha`, `r2`, `fit_ms` map as `float`; `nonzero_coefs` as `long`.
- **ES has HTTPS on.** The planned `http://localhost:9200` output would fail. Used `https://`
  plus `ssl_certificate_authorities => ES http_ca.crt` (certificate still verified).
- **Alpha has 6 distinct values, not 5.** OLS logs `alpha=0.0`. With "top 5 values of alpha"
  the alpha=10 bucket was dropped, hiding Lasso's drop to 4 coefficients. Panels use size 6.
- **Python logs `WARNING`, not `WARN`.** The saved query is `log_level.keyword : "WARNING"`.
- **Dashboard time range is absolute** (the 2 minutes around the run), not "Last 1 hour",
  so it is not empty when opened later or imported elsewhere.
- Index health is yellow: single node, replica cannot be placed. Expected.

## Results (from `sweep.log`, matched against the dashboard)

| Model | alpha | RMSE | R² | nonzero coefs |
|---|---|---|---|---|
| ols | 0 | 54.4331 | 0.5028 | 10 |
| ridge | 0.001 → 10 | 54.4329 → 54.1140 | 0.5028 → 0.5086 | 10 at every alpha |
| lasso | 0.001 → 10 | 54.4315 → 56.0390 | 0.5029 → 0.4731 | 10, 10, 9, 8, 4 |
| elasticnet | 0.001 → 10 | 54.4043 → 66.2265 | 0.5034 → 0.2641 | 10, 10, 10, 10, 9 |

(alpha steps: 0.001, 0.01, 0.1, 1, 10; values shown are first → last.)

- Best R²: **0.5105** (ElasticNet, alpha 0.1; dashboard shows 0.511). Lowest RMSE: 54.0097, same run.
- **Headline (panel 3):** Lasso (L1) cuts nonzero coefficients from 10 to 4 as alpha rises;
  Ridge (L2) keeps all 10. L1 does feature selection, L2 only shrinks.
- Only ElasticNet alpha=10 falls below R² 0.3 and logs a WARNING (over-regularized).

## Files

- `sweep_lr.py` – training sweep, writes `sweep.log`
- `sweep.conf` – Logstash pipeline
- `lr-regularization-sweep.ndjson` – dashboard + 5 panels + data view + saved query (re-import tested: 8/8 OK)
- `screenshots/dashboard_full.png` (all 5 panels), `screenshots/discover.png` (19 docs)
- `build_dashboard.py`, `screenshot.py` – how the dashboard and screenshots were produced
