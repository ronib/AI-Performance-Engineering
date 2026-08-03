# Report: Evaluation Pipeline for Coding-Agent Experiments

## Architecture

```
prepare_run → run_agent → run_eval → summarize_and_log
```

| Task | What it does |
|---|---|
| `prepare_run` | Creates `runs/<run-id>/`, writes `config.json` |
| `run_agent` | Runs `mini-extra swebench`, outputs trajectories + `preds.json` |
| `run_eval` | Runs `swebench.harness.run_evaluation`, outputs logs + reports |
| `summarize_and_log` | Writes `metrics.json` + `manifest.json`, logs to MLflow |

Two DAGs: `evaluate_agent.py` (subprocess, easy mode) and `evaluate_agent_docker.py` (DockerOperator, production).

## How to Run

```bash
# Terminal 1 — MLflow
cd ~/mlops-assignment-e2e-ml-pipeline
source .venv/bin/activate
mlflow server --host 0.0.0.0 --port 5000 --backend-store-uri sqlite:///mlflow.db

# Terminal 2 — Airflow
bash run-airflow-standalone.sh
```

Open http://localhost:8080 → unpause `evaluate_agent` → **Trigger DAG**.

Params: `split=test`, `subset=verified`, `workers=5`, `model=nebius/moonshotai/Kimi-K2.6`, `task_slice=0:3`. Leave `pipeline_run_id` empty to auto-generate.

**Production (docker-compose):**
```bash
docker build -t mlops-assignment . && docker-compose up
```

## Artifact Layout

```
runs/<run-id>/
  config.json          ← params + timestamp
  manifest.json        ← paths index
  metrics.json         ← resolved, submitted, resolve_rate
  run-agent/
    preds.json
    <instance-id>/<instance-id>.traj.json
  run-eval/
    logs/run_evaluation/<run-id>/<model>/<instance-id>/
      report.json, patch.diff, test_output.txt
    <model>.<run-id>.json
```

**Rerun:** `cat runs/<run-id>/config.json` → trigger DAG with same params + `pipeline_run_id=<run-id>`.

## Completed Runs

| Run | Instances | Resolved | Resolve Rate |
|---|---|---|---|
| run1 | 3 | 1 | 33% |
| run2 | 3 | 1 | 33% |
| run3 | 3 | 2 | 67% |
| run4 | 3 | 2 | 67% |

Model: `nebius/moonshotai/Kimi-K2.6` · Instances: `astropy__astropy-12907`, `astropy__astropy-13033`, `astropy__astropy-13236`

## MLflow

Logged per run: params (model, split, subset, workers, task_slice), metrics (resolved_instances, submitted_instances, resolve_rate), tag (artifact_path).

Start the server: `mlflow server --host 0.0.0.0 --port 5000 --backend-store-uri sqlite:///mlflow.db`

## Airflow UI

![Airflow DAG](screenshots/airflow_dag.png)

## Production Files (Phase 3)

| File | Purpose |
|---|---|
| `Dockerfile` | Execution environment for agent + eval |
| `Dockerfile.airflow` | Airflow image with mlflow + docker provider |
| `docker-compose.yaml` | Airflow + MLflow + Postgres |
| `dags/evaluate_agent_docker.py` | DockerOperator DAG |
| `.env.example` | Environment template |

**S3 upload (future):** `aws s3 sync runs/<run-id>/ s3://<bucket>/runs/<run-id>/` then `mlflow.set_tag("s3_uri", uri)`.
