# ELK Monitoring for a Linear Regression Sweep

A training script logs metrics for 16 regression runs. Logstash parses the log,
Elasticsearch stores it, and a Kibana dashboard charts the results.

```
sweep_lr.py -> sweep.log -> Logstash (grok + kv + mutate + date) -> Elasticsearch (lr-sweep) -> Kibana dashboard
```

## What it does

- **Data:** `load_diabetes` from scikit-learn (442 patients, 10 features).
- **Runs:** OLS baseline, plus Ridge, Lasso and ElasticNet at alpha 0.001, 0.01, 0.1, 1 and 10.
- **Logged per run:** `rmse`, `mae`, `r2`, `fit_ms`, `nonzero_coefs`, `intercept` as `key=value` pairs.
- **Warning:** any run with R² below 0.3 also logs a `WARNING` line.

Example log line:

```
2026-11-15 22:12:45,493 - INFO - event=run_complete run_id=11 model=lasso alpha=10.0 rmse=56.0390 mae=45.4161 r2=0.4731 fit_ms=2.722 nonzero_coefs=4 intercept=152.4290
```

## Files

| File | Purpose |
|---|---|
| `sweep_lr.py` | Runs the 16-model sweep and writes `sweep.log` |
| `sweep.log` | Log from the run shown in the screenshots |
| `sweep.conf` | Logstash pipeline |
| `lr-regularization-sweep.ndjson` | Kibana export: dashboard, 5 panels, data view, saved query |
| `build_dashboard.py` | Creates the data view and dashboard through the Kibana API |
| `screenshot.py` | Takes dashboard screenshots with Kibana's bundled headless Chromium |
| `screenshots/` | `dashboard_full.png` (all 5 panels), `discover.png` (all 19 events) |
| `DEVIATIONS.md` | Differences from the reference lab, bugs avoided, results |
| `requirements.txt` | Python packages |

## Requirements

- Elasticsearch, Logstash and Kibana 8.12.0, with security enabled (the default)
- Python 3 with a virtual environment

## How to run

Set the install folder once:

```bash
export ELK=/opt/elk
```

**1. Python environment and training run**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python sweep_lr.py
wc -l sweep.log        # expect 19 lines
```

`sweep_lr.py` writes to an absolute path. Change `filename=` in the script if
your folder is not `~/elk-lab`.

**2. Logstash config**

- Copy `sweep.conf` to `$ELK/logstash-8.12.0/config/`.
- Set `path` to the absolute path of your `sweep.log`. Logstash does not expand `~`.
- Store the `elastic` password in the Logstash keystore:

```bash
$ELK/logstash-8.12.0/bin/logstash-keystore add ES_PW
```

The output connects over HTTPS and checks the certificate against ES's own CA
(`config/certs/http_ca.crt`).

**3. Start the stack** (in this order, each in its own terminal)

```bash
cd $ELK/elasticsearch-8.12.0 && ./bin/elasticsearch
```

```bash
cd $ELK/kibana-8.12.0 && ./bin/kibana
```

```bash
cd $ELK/logstash-8.12.0 && bin/logstash -f config/sweep.conf
```

When Logstash has printed all 19 events, stop it with Ctrl-C. With
`sincedb_path => "/dev/null"`, a restart reads the file again and duplicates
the documents. Before re-ingesting, delete the index first.

**4. Check the index**

```bash
curl -s --cacert $ELK/elasticsearch-8.12.0/config/certs/http_ca.crt -u elastic \
  "https://localhost:9200/_cat/indices/lr-sweep?v"
```

```bash
curl -s --cacert $ELK/elasticsearch-8.12.0/config/certs/http_ca.crt -u elastic \
  "https://localhost:9200/lr-sweep/_mapping/field/rmse?pretty"
```

Expect `docs.count` 19 and `rmse` of type `float`. Health is yellow on a single
node because the replica has nowhere to go. That is expected.

**5. Load the dashboard** (either option)

- **Import:** Kibana → Stack Management → Saved Objects → Import → `lr-regularization-sweep.ndjson`
- **Build through the API:**

```bash
ES_PW='<password>' python build_dashboard.py \
  --from 2026-11-16T03:12:00.000Z --to 2026-11-16T03:14:00.000Z
```

Set `--from` and `--to` to cover the time of your own run (UTC).

Open Kibana at `http://localhost:5601` → Dashboards → **LR Regularization Sweep**.

## Dashboard

| Panel | Shows |
|---|---|
| Best R² | Highest R² of any run |
| Best RMSE by model | Lowest RMSE for each model |
| RMSE vs regularization strength | RMSE at each alpha, one line per model |
| Sparsity induced by alpha | Nonzero coefficients at each alpha, per model |
| Run detail | All 16 runs: model, alpha, RMSE, R², fit time |

The saved query **low-r2 warnings** (`log_level.keyword : "WARNING"`) filters
to the runs with R² below 0.3.

## Results

- **Best run:** ElasticNet at alpha 0.1, with R² 0.5105 and RMSE 54.0097.
- **Lasso vs Ridge:** as alpha rises from 0.001 to 10, Lasso drops from 10
  nonzero coefficients to 4, while Ridge keeps all 10. L1 removes features;
  L2 only shrinks them.
- **Over-regularized:** ElasticNet at alpha 10 falls to R² 0.2641 and is the
  only run that logs a warning.

Full results, and how this differs from the reference lab, are in `DEVIATIONS.md`.
