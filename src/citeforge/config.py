import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()

@dataclass(frozen=True)
class Settings:
    primary_model = os.getenv("CITEFORGE_MODEL", "groq:openai/gpt-oss-20b")
    temperature = 0.0
    timeout_s = 20.0

    input_price_per_1m = 0.05
    output_price_per_1m = 0.08

    min_request_interval_s = 6.5

    trace_log_path = "eval/result/traces.jsonl"

settings = Settings()

