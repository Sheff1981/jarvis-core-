"""Data-only bridge for native model outputs; no external model or code execution."""
import json
from dataclasses import asdict
from .mathematics_core import calculate

def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result

def execute_math_request(raw):
    if type(raw) is not str or len(raw) > 16384:
        raise ValueError("Invalid request size")
    try:
        request = json.loads(raw, object_pairs_hook=_unique)
    except (ValueError, RecursionError) as exc:
        raise ValueError("Invalid JSON request") from exc
    if type(request) is not dict or set(request) != {"operation", "arguments"}:
        raise ValueError("Invalid request schema")
    result = calculate(request["operation"], request["arguments"])
    return {"source": "mathematics_core", "model_generated_answer": False,
            "result": asdict(result)}
