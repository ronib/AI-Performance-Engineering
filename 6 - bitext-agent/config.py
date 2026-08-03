import os
from dotenv import load_dotenv

load_dotenv()

# Models
ROUTER_MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507"
AGENT_MODEL = "meta-llama/Llama-3.3-70B-Instruct"

# Nebius
NEBIUS_API_KEY = os.getenv("NEBIUS_API_KEY")
# NEBIUS_API_KEY =
NEBIUS_URL = "https://api.studio.nebius.ai/v1"
NEBIUS_BASE_URL = "https://api.studio.nebius.ai/v1"

# Agent
MAX_ITERATIONS = 12

# Data
DATA_PATH = "data/bitext.csv"