set -euo pipefail

# Load project env vars (NEBIUS_API_KEY, etc.)
if [ -f .env ]; then
  set -a
  source .env
  set +a
fi

export AIRFLOW_HOME=~/airflow
export AIRFLOW__CORE__DAGS_FOLDER=$(pwd)/dags
export AIRFLOW__CORE__LOAD_EXAMPLES=false

mkdir -p $AIRFLOW_HOME

echo '{"admin": "admin"}' > $AIRFLOW_HOME/simple_auth_manager_passwords.json.generated

apache-airflow standalone
