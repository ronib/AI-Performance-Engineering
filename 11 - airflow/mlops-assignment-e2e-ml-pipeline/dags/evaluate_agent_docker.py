"""
Production-style DAG that uses DockerOperator for agent and eval tasks,
isolating each step in the project container (built from Dockerfile).

Requires:
  - Docker socket mounted at /var/run/docker.sock
  - Project image built: docker build -t mlops-assignment .
  - apache-airflow-providers-docker installed in Airflow
"""

import json
import os
import uuid
from datetime import datetime
from pathlib import Path

import mlflow
from airflow.sdk import dag, task, Param
from airflow.providers.docker.operators.docker import DockerOperator
from docker.types import Mount

PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE = "mlops-assignment:latest"


def _make_run_id() -> str:
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    return f"run_{ts}_{uuid.uuid4().hex[:6]}"


def _collect_metrics(eval_dir: Path) -> dict:
    for path in eval_dir.glob("*.json"):
        try:
            data = json.loads(path.read_text())
            if "resolved_instances" in data:
                return data
        except Exception:
            continue
    return {}


def _write_manifest(run_dir: Path, pipeline_run_id: str) -> None:
    manifest = {
        "run_id": pipeline_run_id,
        "config": str(run_dir / "config.json"),
        "preds": str(run_dir / "run-agent" / "preds.json"),
        "trajectories": str(run_dir / "run-agent"),
        "eval_logs": str(run_dir / "run-eval"),
        "metrics": str(run_dir / "metrics.json"),
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))


def _log_to_mlflow(pipeline_run_id: str, config: dict, metrics: dict, run_dir: Path) -> None:
    submitted = metrics.get("submitted_instances", 0)
    resolved = metrics.get("resolved_instances", 0)
    resolve_rate = resolved / submitted if submitted > 0 else 0.0

    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{PROJECT_ROOT}/mlflow.db")
    mlflow.set_tracking_uri(tracking_uri)

    with mlflow.start_run(run_name=pipeline_run_id):
        mlflow.log_params(config)
        mlflow.log_metrics({
            "submitted_instances": submitted,
            "completed_instances": metrics.get("completed_instances", 0),
            "resolved_instances": resolved,
            "error_instances": metrics.get("error_instances", 0),
            "resolve_rate": resolve_rate,
        })
        mlflow.set_tag("artifact_path", str(run_dir))


@dag(
    dag_id="evaluate_agent_docker",
    start_date=datetime(2024, 1, 1),
    schedule=None,
    catchup=False,
    params={
        "split": Param("test", type="string", description="SWE-bench dataset split"),
        "subset": Param("verified", type="string", description="SWE-bench dataset subset"),
        "workers": Param(5, type="integer", description="Parallelism for agent and eval"),
        "model": Param("nebius/moonshotai/Kimi-K2.6", type="string", description="LLM model ID"),
        "task_slice": Param("0:3", type="string", description="Instance slice, e.g. '0:3'"),
        "pipeline_run_id": Param("", type="string", description="Leave empty to auto-generate"),
        "cost_limit": Param("0", type="string", description="Agent cost limit"),
    },
)
def evaluate_agent_docker():

    @task
    def prepare_run(**context) -> str:
        params = context["params"]
        pipeline_run_id = params["pipeline_run_id"].strip() or _make_run_id()

        run_dir = PROJECT_ROOT / "runs" / pipeline_run_id
        (run_dir / "run-agent").mkdir(parents=True, exist_ok=True)
        (run_dir / "run-eval").mkdir(parents=True, exist_ok=True)

        config = {
            "run_id": pipeline_run_id,
            "split": params["split"],
            "subset": params["subset"],
            "workers": params["workers"],
            "model": params["model"],
            "task_slice": params["task_slice"],
            "cost_limit": params["cost_limit"],
            "created_at": datetime.utcnow().isoformat() + "Z",
        }
        (run_dir / "config.json").write_text(json.dumps(config, indent=2))
        return pipeline_run_id

    @task
    def run_agent(pipeline_run_id: str, **context) -> str:
        params = context["params"]
        agent_out = f"/mlops-assignment/runs/{pipeline_run_id}/run-agent"

        cmd = (
            f"mini-extra swebench"
            f" --subset {params['subset']}"
            f" --split {params['split']}"
            f" --model {params['model']}"
            f" --slice {params['task_slice']}"
            f" --workers {params['workers']}"
            f" -o {agent_out}"
        )

        DockerOperator(
            task_id="run_agent_container",
            image=IMAGE,
            command=cmd,
            mounts=[
                Mount(
                    source=str(PROJECT_ROOT),
                    target="/mlops-assignment",
                    type="bind",
                )
            ],
            environment={
                "MSWEA_COST_TRACKING": "ignore_errors",
                "NEBIUS_API_KEY": os.environ.get("NEBIUS_API_KEY", ""),
            },
            docker_url="unix://var/run/docker.sock",
            auto_remove="success",
            retrieve_output=False,
        ).execute(context)

        return str(PROJECT_ROOT / "runs" / pipeline_run_id / "run-agent" / "preds.json")

    @task
    def run_eval(pipeline_run_id: str, preds_path: str, **context) -> str:
        params = context["params"]
        eval_dir_container = f"/mlops-assignment/runs/{pipeline_run_id}/run-eval"

        cmd = (
            f"bash -c 'cd {eval_dir_container} && "
            f"python -m swebench.harness.run_evaluation"
            f" --dataset_name princeton-nlp/SWE-bench_Verified"
            f" --predictions_path {preds_path.replace(str(PROJECT_ROOT), \"/mlops-assignment\")}"
            f" --max_workers {params['workers']}"
            f" --run_id {pipeline_run_id}'"
        )

        DockerOperator(
            task_id="run_eval_container",
            image=IMAGE,
            command=cmd,
            mounts=[
                Mount(
                    source=str(PROJECT_ROOT),
                    target="/mlops-assignment",
                    type="bind",
                ),
                Mount(
                    source="/var/run/docker.sock",
                    target="/var/run/docker.sock",
                    type="bind",
                ),
            ],
            environment={"NEBIUS_API_KEY": os.environ.get("NEBIUS_API_KEY", "")},
            docker_url="unix://var/run/docker.sock",
            auto_remove="success",
            retrieve_output=False,
        ).execute(context)

        return str(PROJECT_ROOT / "runs" / pipeline_run_id / "run-eval")

    @task
    def summarize_and_log(pipeline_run_id: str, eval_dir: str) -> None:
        run_dir = PROJECT_ROOT / "runs" / pipeline_run_id
        config = json.loads((run_dir / "config.json").read_text())

        metrics = _collect_metrics(Path(eval_dir))
        (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

        _write_manifest(run_dir, pipeline_run_id)
        _log_to_mlflow(pipeline_run_id, config, metrics, run_dir)

    pipeline_run_id = prepare_run()
    preds = run_agent(pipeline_run_id)
    eval_out = run_eval(pipeline_run_id, preds)
    summarize_and_log(pipeline_run_id, eval_out)


evaluate_agent_docker()
