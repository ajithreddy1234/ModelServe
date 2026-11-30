# ModelServe

A small CPU inference service for a synthetic churn classifier. Two trained PyTorch bundles are committed so a fresh checkout can serve a prediction without retraining. FastAPI validates five numeric features, PostgreSQL records outcomes, and MLflow tracks the experiments and registers loadable models.

## Run on your laptop

Install Docker with Compose v2.20 or later. Run these commands from this repository. Keep the generated password for later restarts.

```sh
# First launch only
(umask 077 && echo "POSTGRES_PASSWORD=$(openssl rand -hex 24)" > .env)
docker compose up --build -d
docker compose logs -f register  # finishes after registering both versions
```

Open http://localhost:8000/docs for the interactive API and http://localhost:5000 for MLflow. Under Experiments, open churn-training to compare runs. Under Models, open ModelServe and inspect aliases release-v1 and release-v2. The register container exiting successfully is expected. Persistent volumes retain request history, MLflow metadata and model artifacts across restarts. Use `docker compose down` to stop.

```sh
base=http://localhost:8000
curl -s "$base/health"
curl -s "$base/ready"
curl -s "$base/models"
payload='{"tenure_months":12,"monthly_spend":80,"support_tickets":2,"active_days":18,"late_payments":1}'
curl -s -H 'Content-Type: application/json' -d "$payload" "$base/predict?version=v1"
curl -s -H 'Content-Type: application/json' -d "$payload" "$base/predict?version=v2"
curl -i -H 'Content-Type: application/json' -d '{}' "$base/predict"
curl -i -H 'Content-Type: application/json' -d "$payload" "$base/predict?version=v9"
curl -s "$base/metrics/summary"
docker compose exec postgres psql -U modelserve -c 'SELECT * FROM request_logs ORDER BY timestamp DESC LIMIT 8;'
```

For this example v1 returns probability about 0.32493 and v2 about 0.39613. Both produce label 0 at threshold 0.5. Every response includes X-Request-ID. A successful prediction also includes that identifier in its JSON body. Invalid fields yield 422. A valid request for an unknown version yields 404. Omitting version selects v1.

## Architecture

```text
Synthetic labelled records
  | stratified split, fit scaler on training rows
  v
train.py ----> bundles/v1 and bundles/v2 ----> register.py ----> MLflow runs + registry
                        |
                        | load approved versions at startup
                        v
Client ----> FastAPI validation ----> ordered features ----> saved scaler
                 |                                               |
                 |                                    PyTorch probability + label
                 |                                               |
                 +-------- status, version, request ID <---------+
                                      |
                                 PostgreSQL ----> /metrics/summary
```

## File walkthrough

| File | Responsibility and interview talking point |
|---|---|
| model.py | Defines the strict five-field contract, neural network and bundle loader. The loader checks schema compatibility, loads weights on CPU and reapplies training feature order and scaling. |
| train.py | Generates reproducible noisy labels, fits the scaler on 1,800 training rows and evaluates both models on the same 600 held-out rows. Each network uses Adam and binary cross entropy with logits. |
| bundles/v1 and bundles/v2 | Each weights.pt contains a state dictionary. Each bundle.json contains fitted means/scales, ordered fields, input schema, hyperparameters, evaluation metrics and decision threshold. Together they are the release unit. |
| register.py | Logs training parameters and measured metrics for each bundle and packages a loadable MLflow Python model with the bundle. Registry aliases release-v1/release-v2 map the API versions to registry-generated version numbers. A digest prevents repeat publication of identical current aliases in sequential runs. |
| api.py | Loads the approved bundles once, uses eval mode and inference_mode for each prediction, runs a smoke input for readiness, and records request outcomes including validation failures. |
| database.py | Defines the SQLAlchemy request table and computes percentiles and rates in PostgreSQL. |
| test_api.py | Exercises FastAPI with actual bundles and SQL writes. Fixed reference probabilities check scaling, feature order and version selection. |
| test_registry.py | Registers both bundles, repeats registration, reloads both registry aliases and compares their predictions with local serving. |
| requirements.txt | Pins runtime packages. CI installs a CPU PyTorch wheel first. |
| Dockerfile and .dockerignore | Package source and approved bundles while excluding local environments, credentials and Git history. |
| docker-compose.yml | Connects the API, PostgreSQL, MLflow server and one-shot registry publisher. MLflow uses its own persistent SQLite metadata store and local artifact volume. |
| .github/workflows/ci.yml | Tests against real PostgreSQL and MLflow on push, builds the API image and optionally deploys that exact image to EC2. |
| .gitignore | Keeps virtual environments, caches and local secrets out of commits. |

## Model comparison

| Version | Hidden units | Learning rate | Epochs | Accuracy | F1 | ROC AUC |
|---|---:|---:|---:|---:|---:|---:|
| v1 | 8 | 0.020 | 60 | 0.727 | 0.663 | 0.773 |
| v2 | 16 | 0.012 | 80 | 0.720 | 0.654 | 0.773 |

V1 edges ahead on this synthetic split. Accuracy counts correct labels, F1 balances positive-class precision and recall, and AUC measures ranking across thresholds. Each prediction uses a sigmoid followed by a fixed threshold. The synthetic label depends on tenure, spending, support contacts, usage and late payments with random noise. These results describe that generator.

## Monitoring and trade-offs

Latency measures application processing through response creation, before the synchronous audit insert. p50 is the median and p95 describes the upper tail. Error rate divides failed prediction requests by all prediction requests for the requested version. Predicted-positive rate averages successful binary labels. A version with only errors has a null positive rate. Metrics aggregate all recorded history. Health and metrics requests are logged and excluded from the prediction summary. A database logging failure returns 503 and writes to the application log. Database unavailability can therefore affect the probes as well.

Readiness executes both models on a real example. The API allowlist and bundles are pinned in the image. Updating a registry alias alone does not change a running API. To release new weights, update the approved bundle, update its expected prediction test after review, rebuild, register and deploy. Compare accuracy with labelled outcomes; prediction distributions by themselves only show how the model's outputs changed.

## Training and tests outside Docker

Use Python 3.11 in a virtual environment. From the project directory:

```sh
pip install -r requirements.txt pytest httpx
python train.py
MLFLOW_TRACKING_URI=http://localhost:5000 python register.py
# Point this at a dedicated, disposable PostgreSQL database. Tests clear its request_logs table.
TEST_DATABASE_URL=postgresql+psycopg2://user:password@localhost/modelserve_test TEST_MLFLOW=1 python -m pytest -q
```

The training command replaces both local bundles. The registry test uses temporary tracking storage. With no test environment variables, pytest runs endpoint tests against temporary SQLite and skips the two explicit integration tests. Run the application natively with DATABASE_URL set to a PostgreSQL URL and `uvicorn api:app`. In Compose, database access is internal to the stack.

## Optional EC2 deployment

Use a Linux x86-64 EC2 instance with Docker Engine, the Compose plugin, curl, Python 3 and enough disk and memory to run the stack. Create `~/modelserve` and its `.env` using the password command above. Keep the same password for the existing PostgreSQL volume.

In the private GitHub repository, open **Settings → Actions → Runners → New self-hosted runner** and select **Linux / x64**. Run the displayed setup commands on the EC2 host as the user who owns `~/modelserve`. Add `--labels modelserve-ec2` to the configuration command. The runner user needs noninteractive sudo access to Docker. Keep the runner dedicated to this private repository and run only trusted workflows there. Follow GitHub's service setup if it should remain online after the SSH session ends.

Set the repository Actions variable `DEPLOY_EC2` to `true`. A push to `main` or a manual run of **Test and build** on `main` builds and tests on a GitHub-hosted runner. The EC2 runner downloads that tested image, starts the stack and verifies API readiness, a v2 prediction and both MLflow aliases. PostgreSQL and MLflow data remain in their existing volumes. API and MLflow ports bind to loopback, so use SSH port forwarding for a browser demo.

## Two-minute interview demo

Start with the business question: how can a downstream application request a repeatable churn score and trace which model produced it? Show the two training runs in MLflow. Send the same payload to both aliases in the API, then send an invalid payload. Use the request ID to find a database row and show how that error changes the version summary. End by explaining why delayed customer outcomes would be needed to measure production accuracy.
