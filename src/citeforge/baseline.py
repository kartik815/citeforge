import json
import time
from pathlib import Path
from langchain_core.output_parsers import StrOutputParser
from langchain.chat_models import init_chat_model

from citeforge.config import settings
from citeforge.observability import JsonTraceTracker
from citeforge.prompts.registry import PROMPT_REGISTRY

def run_baseline(prompt_version: str = "baseline_v1"):
    golden_path = Path("evals/golden_set.jsonl")
    out_path = Path("evals/results/baseline.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    items = [
        json.loads(line) for line in golden_path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]

    llm = init_chat_model(settings.primary_model, temperature = settings.temperature, timeout=settings.timeout_s)
    chain = PROMPT_REGISTRY[prompt_version]|llm|StrOutputParser()

    tracker = JsonTraceTracker(prompt_version=prompt_version)
    results = []

    for i, item in enumerate(items, start=1):
        print(f"[{i}/{len(items)}] {item['id']} ({item['type']}): {item['question']}")        
        ans = chain.invoke({"question": item["question"]}, config={"callbacks":[tracker]}).strip()
        results.append({**item, "answer": ans})
        print(f"  -> {ans[:120].replace(chr(10), ' ')}...")

        if i < len(items):
            time.sleep(settings.min_request_interval_s)

    report = {
        "model":settings.primary_model,
        "prompt_version":prompt_version,
        "metrics":tracker.summary(),
        "results":results
    }

    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved baseline to {out_path} | Summary: {report['metrics']}")

if __name__ == "__main__":
    run_baseline()    




