import json
import os
import subprocess
import uuid
from datetime import datetime
from pathlib import Path

import mlflow
from airflow.sdk import dag, task, Param

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SWEBENCH_CONFIG = PROJECT_ROOT / "mini-swe-agent" / "src" / "minisweagent" / "config" / "benchmarks" / "swebench.yaml"


# --- helpers ---

def _make_run_id() -> str:
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    return f"run_{ts}_{uuid.uuid4().hex[:6]}"


def _collect_metrics(eval_dir: Path) -> dict:
    """Parse the SWE-bench summary JSON that the harness writes to eval_dir."""
    candidates = list(eval_dir.glob("*.json"))
    for path in candidates:
        try:
            data = json.loads(path.read_text())
            if "resolved_instances" in data:
                return data
        except Exception:
            continue
    return {}


def _write_manifest(run_dir: Path, run_id: str) -> None:
    manifest = {
        "run_id": run_id,
        "config": str(run_dir / "config.json"),
        "preds": str(run_dir / "run-agent" / "preds.json"),
        "trajectories": str(run_dir / "run-agent"),
        "eval_logs": str(run_dir / "run-eval"),
        "metrics": str(run_dir / "metrics.json"),
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))


def _log_to_mlflow(run_id: str, config: dict, metrics: dict, run_dir: Path) -> None:
    submitted = metrics.get("submitted_instances", 0)
    resolved = metrics.get("resolved_instances", 0)
    resolve_rate = resolved / submitted if submitted > 0 else 0.0

    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{PROJECT_ROOT}/mlflow.db")
    mlflow.set_tracking_uri(tracking_uri)

    with mlflow.start_run(run_name=run_id):
        mlflow.log_params(config)
        mlflow.log_metrics({
            "submitted_instances": submitted,
            "completed_instances": metrics.get("completed_instances", 0),
            "resolved_instances": resolved,
            "error_instances": metrics.get("error_instances", 0),
            "resolve_rate": resolve_rate,
        })
        mlflow.set_tag("artifact_path", str(run_dir))
        try:
            mlflow.log_artifacts(str(run_dir), artifact_path="run")
        except Exception as e:
            mlflow.set_tag("artifact_upload_error", str(e))


# --- DAG ---

@dag(
    dag_id="evaluate_agent",
    start_date=datetime(2024, 1, 1),
    schedule=None,
    catchup=False,
    params={
        "split": Param("test", type="string", description="SWE-bench dataset split"),
        "subset": Param("verified", type="string", description="SWE-bench dataset subset"),
        "workers": Param(5, type="integer", description="Parallelism for agent and eval"),
        "model": Param("nebius/moonshotai/Kimi-K2.6", type="string", description="LLM model ID"),
        "task_slice": Param("0:3", type="string", description="Instance slice to run, e.g. '0:3'"),
        "pipeline_run_id": Param("", type="string", description="Leave empty to auto-generate"),
        "cost_limit": Param("0", type="string", description="Agent cost limit; '0' uses ignore_errors mode"),
    },
)
def evaluate_agent():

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
        agent_out = PROJECT_ROOT / "runs" / pipeline_run_id / "run-agent"

        cmd = [
            "uv", "run", "mini-extra", "swebench",
            "--subset", params["subset"],
            "--split", params["split"],
            "--model", params["model"],
            "--slice", params["task_slice"],
            "--workers", str(params["workers"]),
            "-o", str(agent_out),
        ]
        if SWEBENCH_CONFIG.exists():
            cmd += ["--config", str(SWEBENCH_CONFIG)]

        env = {**os.environ, "MSWEA_COST_TRACKING": "ignore_errors"}
        subprocess.run(cmd, cwd=PROJECT_ROOT, env=env, check=True)

        return str(agent_out / "preds.json")

    @task
    def run_eval(pipeline_run_id: str, preds_path: str, **context) -> str:
        params = context["params"]
        eval_dir = PROJECT_ROOT / "runs" / pipeline_run_id / "run-eval"

        cmd = [
            "uv", "run", "python", "-m", "swebench.harness.run_evaluation",
            "--dataset_name", "princeton-nlp/SWE-bench_Verified",
            "--predictions_path", preds_path,
            "--max_workers", str(params["workers"]),
            "--run_id", pipeline_run_id,
        ]
        # Run from eval_dir so harness logs land inside runs/<run-id>/run-eval/
        subprocess.run(cmd, cwd=str(eval_dir), check=True)

        return str(eval_dir)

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


evaluate_agent()
