"""The VLM proposes hypotheses from a closed vocabulary; it never chooses a fix.

The reply is constrained by a JSON schema (an enum of hypothesis ids), so the schema-echo failures of free-form
recommendation output cannot occur. Proposed hypotheses are then decided by measurement (probes.registry.adjudicate).
Free-text "other" hypotheses are kept in the record and never trigger an action.
"""
import base64
import json
from pathlib import Path
from typing import Dict, List, Optional

import requests

MAX_HYPOTHESES = 3


def schema(vocab: List[Dict]) -> Dict:
    ids = [h["id"] for h in vocab]
    return {"type": "object", "additionalProperties": False, "required": ["hypotheses"], "properties": {
        "hypotheses": {"type": "array", "maxItems": MAX_HYPOTHESES, "items": {
            "type": "object", "additionalProperties": False, "required": ["id", "reason"],
            "properties": {"id": {"type": "string", "enum": ids}, "reason": {"type": "string"}}}},
        "other": {"type": "string"}}}


def build_messages(vocab: List[Dict], image_paths: List[str]) -> List[Dict]:
    menu = "\n".join(f"- {h['id']}: {h['text']}" for h in vocab)
    content = [{"type": "text", "text":
                "These are images a trained classifier got wrong. Look at them together. Choose up to three hypotheses "
                "from the list that best describe what is unusual about these images, with one short reason each. "
                "Use the exact id. Mention anything else only in 'other'.\n" + menu}]
    for p in image_paths:
        b = base64.b64encode(Path(p).read_bytes()).decode()
        content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b}"}})
    return [{"role": "user", "content": content}]


def _post(url: str, body: Dict, timeout: int = 300) -> Dict:
    r = requests.post(url, json=body, timeout=timeout)
    r.raise_for_status()
    return r.json()


def propose(vocab: List[Dict], image_paths: List[str], port: int, model: str, temperature: float = 0.0,
            post=_post) -> Dict:
    """Returns {"hypotheses": [{id, reason}], "other": str, "source": "vlm" | "failed"}. Never raises on a bad reply."""
    body = {"model": model, "messages": build_messages(vocab, image_paths), "temperature": temperature, "max_tokens": 400,
            "response_format": {"type": "json_schema", "json_schema": {"name": "hypotheses", "strict": True, "schema": schema(vocab)}}}
    try:
        text = post(f"http://localhost:{port}/v1/chat/completions", body)["choices"][0]["message"]["content"]
        obj = json.loads(text)
        ids = {h["id"] for h in vocab}
        hyp = [h for h in obj.get("hypotheses", []) if h.get("id") in ids][:MAX_HYPOTHESES]
        return {"hypotheses": hyp, "other": str(obj.get("other", "")), "source": "vlm"}
    except Exception as exc:
        return {"hypotheses": [], "other": "", "source": "failed", "error": str(exc)[:200]}
