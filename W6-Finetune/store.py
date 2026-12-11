import os
from pathlib import Path

cwd = Path.cwd().resolve()
repo_root = next((p for p in [cwd, *cwd.parents] if (p / ".git").exists()), cwd)
week_dir = repo_root / "W6-Finetune"
os.environ["HF_HOME"] = str(week_dir / "hf-cache")

from dotenv import load_dotenv
from huggingface_hub import login
from openai import AzureOpenAI

load_dotenv(repo_root / ".env", override=True)

HF_USERNAME = os.getenv("HF_USERNAME", "ed-donner")
PREPROCESS_MODEL = "gpt-4o-mini"


def hf_login():
    login(os.getenv("HF_TOKEN"))


def azure_openai():
    return AzureOpenAI(
        azure_endpoint=os.getenv("GPT_ENDPOINT"),
        api_key=os.getenv("GPT_KEY"),
        api_version=os.getenv("GPT_API_VERSION"),
        max_retries=8,
        timeout=120.0,
    )
