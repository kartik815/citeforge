import time
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from langchain_core.callbacks import BaseCallbackHandler
from citeforge.config import settings

class JsonTraceTracker(BaseCallbackHandler):
    def __init__(self, prompt_version:str = "baseline_v1", model_name: str | None = None):
        self.prompt_version = prompt_version
        self.model_name = model_name or settings.primary_model
        self.records:list[dict]=[]
        self.start_times : dict = {}

        self.log_path = Path(settings.trace_log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def on_llm_start(self, serialized, prompts, run_id, **kwargs):
        self.start_times[run_id] = time.perf_counter()

    def on_llm_end(self, response, run_id, **kwargs):
        elapsed = time.perf_counter() - self.start_times.pop(run_id, time.perf_counter())
        usage={}
        try:
            usage = response.generations[0][0].message.usage_metadata or {}
        except (IndexError, AttributeError) as e:
          print(e)

        in_tok = usage.get("input_tokens", 0)  
        out_tok = usage.get("output_tokens", 0)

        cost = (in_tok * settings.input_price_per_1m + out_tok * settings.output_price_per_1m)/1_000_000

        record = {
            "request_id" : str(uuid.uuid4())[:8],
            "timestamp" : datetime.now(timezone.utc).isoformat(),
            "model" : self.model_name,
            "prompt_version" : self.prompt_version,
            "input_tokens" : in_tok,
            "output_tokens" : out_tok,
            "latency_s" : round(elapsed, 3),
            "cost_usd" : round(cost, 6),
        }

        self.records.append(record)

        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def summary(self)->dict:
        if not self.records:
            return {"count":0, "total_cost_usd":0.0, "avg_latency_s":0.0}

        return {
            "count":len(self.records),
            "total_cost_usd":round(sum(map(lambda r: r["cost_usd"], self.records)), 6),
            "avg_latency_s":round(sum(r["latency_s"] for r in self.records)/len(self.records), 3)
        }
