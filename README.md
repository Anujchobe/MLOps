# Lab 3 (ELK): model comparison and drift monitoring

I built this on the course ELK lab ([tutorial video](https://youtu.be/sBqWEH5VKJY)). The base lab trains one linear model, writes plain-text logs, and ships them to Elasticsearch through Logstash. I changed the dataset, the modelling, the log format and the dashboard.

![Kibana dashboard](dashboard.png)

## What I changed

| | Base lab | My version |
|---|---|---|
| Dataset | Course example | I use scikit-learn's breast-cancer data (569 samples, 30 features, binary) with an 80/20 stratified split |
| Model | One linear regression model | I compare scaled logistic regression, random forest and histogram gradient boosting with 5-fold stratified CV, pick the best by mean F1, and score it once on a held-out test set |
| Logs | Plain text, parsed with grok | I write one JSON object per line, so metrics arrive in Elasticsearch as numeric fields |
| Monitoring | None | I simulate serving: the chosen model scores 11 batches with increasing Gaussian noise, and I log a WARNING whenever accuracy drops below 0.85 |
| Dashboard | Discover only | I built a 5-panel Kibana dashboard and exported it as `dashboard.ndjson` |

## Pipeline

```
train_model.py -> logs/training.jsonl -> Logstash -> Elasticsearch (index: lab3-training) -> Kibana
```

- **Logstash:** I read the file with the `json` codec, set `@timestamp` from the script's own `ts` field (so each event carries the time it happened, not the time Logstash read it), and write to `lab3-training`.
- **Idempotent ingest:** I set each document's id to `run_id-seq`. When Logstash re-reads the file (on a restart, since `sincedb_path => /dev/null`), it overwrites documents instead of duplicating them.
- **Reproducibility:** I seed every random step with `SEED = 42`, so reruns give identical metrics. Training times vary by machine.

## Setup (macOS, Apple Silicon, Elastic Stack 9.5.7)

I run ELK from extracted tarballs in `~/elk`, outside the repo. I downloaded them with `curl` rather than a browser so macOS doesn't quarantine the bundled Java.

```bash
mkdir -p ~/elk && cd ~/elk
VERSION=9.5.7
for p in elasticsearch kibana logstash; do
  curl -O https://artifacts.elastic.co/downloads/$p/$p-$VERSION-darwin-aarch64.tar.gz
done
for f in *.tar.gz; do tar -xzf "$f"; done
```

I configure Elasticsearch **before its first start**. Otherwise 9.x switches security on and generates certificates.

```bash
cd ~/elk/elasticsearch-9.5.7
cat >> config/elasticsearch.yml <<'YML'
xpack.security.enabled: false
xpack.security.enrollment.enabled: false
xpack.ml.enabled: false
YML
printf -- "-Xms1g\n-Xmx1g\n" > config/jvm.options.d/heap.options   # cap heap at 1 GB
bin/elasticsearch
```

Then I start Kibana in a new terminal:

```bash
cd ~/elk/kibana-9.5.7
echo 'elasticsearch.hosts: ["http://localhost:9200"]' >> config/kibana.yml
bin/kibana            # http://localhost:5601
```

I didn't install Java separately, because Elasticsearch and Logstash bundle their own JDK. I disabled security because the stack runs only on my laptop.

## Run

```bash
cd Labs/ELK_Labs/lab3_model-compare_anuj
python3 -m venv .venv && source .venv/bin/activate
pip install scikit-learn numpy
python train_model.py

# set the absolute log path in logstash.conf, then:
~/elk/logstash-9.5.7/bin/logstash -f "$(pwd)/logstash.conf"

curl "localhost:9200/lab3-training/_count?pretty"   # 33 documents per run
```

To load my dashboard, open Kibana -> Saved objects -> Import, choose `dashboard.ndjson`, and set the time range to cover the run.

## Results

**Cross-validation (5 folds, F1, mean +/- std across folds)**

| Model | CV F1 | Avg train time per fold* |
|---|---|---|
| Logistic regression (scaled) | **0.9826 +/- 0.0077** | 3.6 ms |
| Random forest (300 trees) | 0.9700 +/- 0.0147 | 134 ms |
| Histogram gradient boosting | 0.9703 +/- 0.0124 | 326 ms |

\*I measured these on my Apple Silicon MacBook Pro; times vary by machine.

**Held-out test set:** logistic regression scored F1 0.9861.

**Serving simulation (noise in units of each feature's training std)**

| Noise | 0.0 | 0.4 | 0.8 | 1.2 | 1.6 | 2.0 |
|---|---|---|---|---|---|---|
| Accuracy | 0.9825 | 0.9649 | 0.9035 | 0.9211 | 0.8246 | 0.7895 |

Batches 7-10 (noise >= 1.4) fell below 0.85, and the script logged a WARNING for each one (4 in total).

## Findings

1. **The simplest model won.** On this small, nearly linearly separable dataset, scaled logistic regression beat both tree ensembles on F1, varied least between folds, and trained about 90x faster than gradient boosting.
2. **Confidence didn't reveal the drift.** As I raised the noise, accuracy fell from 0.98 to 0.79 while mean prediction confidence stayed around 0.95. The noise spreads out the standardized inputs, which pushes the logistic-regression scores further from the decision boundary and makes the predicted probabilities more extreme. If I monitored confidence alone, without labels, I would miss this drift entirely. To catch it, I'd need input-distribution checks (feature statistics compared against the training data) or delayed ground-truth labels.
3. **Structured logs made the dashboard possible.** With plain-text logs, the metrics sit inside a message string. With JSON, Kibana gets typed numeric fields it can average, chart and alert on.

## Problems I found in the base lab's instructions

- The base `logstash.conf` applies `codec => "json"` to plain-text logs, so Logstash tags every event with `_jsonparsefailure`. My logs really are JSON, so the codec now fits.
- Its grok pattern captures into `message`, a field that already exists, so Logstash turns `message` into an array of the raw line plus the parsed text unless you set `overwrite => ["message"]`. Switching to structured logs removed my need for grok.
- On Elasticsearch 8.x and 9.x, you have to put the security settings in `elasticsearch.yml` before the first start, not after.

## Limitations

- I used one small dataset (569 samples). The CV gaps between models are within about one standard deviation, so I treat the ranking as suggestive rather than definitive.
- Each serving batch reuses the same 114 test rows with fresh noise, so per-batch accuracy moves in steps of about 0.009 and bounces around. The uptick at batch 6 is noise, not recovery.
- I simulated drift with synthetic Gaussian noise, not a real distribution shift.
