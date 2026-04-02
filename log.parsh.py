#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ollama-powered Log Parser (patched)

"""

import os, re, json, argparse, time, sys
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any

# ---- HTTP helper without external deps (uses urllib) ----
import urllib.request
import urllib.error

# ---------- Defaults ----------
DEFAULT_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434").strip().rstrip("/")
DEFAULT_MODEL = os.getenv("OLLAMA_MODEL", "mistral").strip()
DEFAULT_CTX = int(os.getenv("OLLAMA_NUM_CTX", "8192"))
TIMEOUT_S = int(os.getenv("OLLAMA_TIMEOUT", "120"))   # base per-try timeout
RETRY = int(os.getenv("OLLAMA_RETRY", "3"))           # total attempts

# Disable proxies for local Ollama to avoid Windows proxy quirks
if os.environ.get("NO_PROXY") is None:
    os.environ["NO_PROXY"] = "127.0.0.1,localhost"
# Force urllib to ignore proxies
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
urllib.request.install_opener(opener)

# ---------- JSON schema hint ----------
JSON_SCHEMA_HINT = (
    """
Return ONLY strict JSON with this schema:
{
  "summary": "1-2 sentence overview of what the log contains",
  "key_issues": [
    {
      "title": "short issue title",
      "severity": "critical|error|warning|info",
      "evidence": [
        {"line_no": <int or null>, "snippet": "short relevant excerpt"}
      ],
      "occurrences": <int>
    }
  ],
  "recommendations": [
    {
      "title": "actionable step",
      "priority": "high|medium|low",
      "rationale": "why this helps",
      "maps_to_issues": ["title(s) from key_issues"]
    }
  ],
  "metadata": {
    "detected_time_range": {"start": "YYYY-MM-DD HH:MM:SS.sss", "end": "..."},
    "components": [],
    "assumptions": []
  }
}
"""
)

SYSTEM_PROMPT = f"""
You are a senior SRE/Platform engineer. Analyze the provided log CHUNK and produce
a terse, high-signal incident-style JSON summary. Avoid speculation. Be precise.
If the chunk contains repeated tables or artifacts, avoid double-count counts.
{JSON_SCHEMA_HINT}
"""

REDUCER_SYSTEM_PROMPT = f"""
You are combining multiple JSON summaries from separate log chunks into one final JSON.
Merge issues (deduplicate by semantic equivalence), sum occurrences, keep strongest severity.
Ensure final JSON adheres to the same schema. Be concise and accurate.
{JSON_SCHEMA_HINT}
"""

# ---------- Utilities ----------
def normalize_host(h: str) -> str:
    return (h or "http://127.0.0.1:11434").strip().rstrip("/")

def normalize_model(model: str) -> str:
    aliases = {
        "mistral:7b-instruct": "mistral",
        "mistral-instruct": "mistral",
        "mistral-7b-instruct": "mistral",
    }
    return aliases.get((model or "").strip(), (model or "").strip())

def ping_ollama(host: str, timeout: int = 10) -> None:
    url = f"{host}/api/tags"
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if resp.status != 200:
            raise RuntimeError(f"Ollama ping failed: HTTP {resp.status}")

def _get_server_tags(host: str, timeout: int = 10) -> List[str]:
    url = f"{normalize_host(host)}/api/tags"
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="ignore"))
    names = [m.get("name") for m in data.get("models", []) if isinstance(m, dict)]
    return [n for n in names if n]

def model_available(host: str, model: str, timeout: int = 10) -> bool:
    return model in _get_server_tags(host, timeout=timeout)

def resolve_model_tag(host: str, requested: str, timeout: int = 10) -> str:
    """
    If the exact tag isn't listed on the server, resolve by base:
    requested 'mistral' -> use 'mistral:latest' if that's present.
    """
    requested = (requested or "").strip()
    if not requested:
        return requested
    names = _get_server_tags(host, timeout=timeout)

    # Exact match?
    if requested in names:
        return requested

    # Match by base (before ':')
    base = requested.split(":", 1)[0].lower()
    same_base = [n for n in names if n.split(":", 1)[0].lower() == base]
    if same_base:
        # Prefer :latest when available, else first match
        for cand in same_base:
            if cand.endswith(":latest"):
                return cand
        return same_base[0]

    # No luck — keep original
    return requested

def read_all_text(path: Path) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()

def list_files(input_path: Path) -> List[Path]:
    if input_path.is_file():
        return [input_path]
    return [p for p in input_path.rglob("*") if p.is_file()]

def approx_chunk(text: str, target_size: int = 12000, overlap: int = 800) -> List[str]:
    """Character-based chunking with real overlaps to preserve context."""
    if target_size <= 0:
        return [text]
    chunks = []
    i = 0
    L = len(text)
    while i < L:
        j = min(i + target_size, L)
        chunks.append(text[i:j])
        if j >= L:
            break
        i = max(0, j - overlap)  # actual overlap
    return chunks

def extract_deterministic_metrics(text: str) -> Dict[str, Any]:
    # Common timestamp pattern (supports comma/period milliseconds)
    timestamps = re.findall(r"(20\d{2}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}[.,]\d{3})", text)
    start_ts = timestamps[0].replace(",", ".") if timestamps else None
    end_ts = timestamps[-1].replace(",", ".") if timestamps else None

    # Log levels
    level_counts = {lvl: len(re.findall(rf"\b{lvl}\b", text)) for lvl in ["CRITICAL", "ERROR", "WARN", "WARNING", "INFO", "DEBUG"]}

    # Error codes like ABC_XYZ123, CIHQ_E006, etc.
    err_codes = re.findall(r"\b[A-Z]{3,}_[A-Z0-9]+\b", text)
    err_count_map = {c: err_codes.count(c) for c in set(err_codes)}

    # S3 paths & run_id
    s3_paths = sorted(set(re.findall(r"s3://[^\s\"']+", text)))
    run_ids = sorted(set(re.findall(r"run_id=([a-f0-9\-]{36})", text)))

    # Simple pass/fail tallies
    passed = len(re.findall(r"\bPassed\b", text))
    failed = len(re.findall(r"\bFailed\b", text))

    return {
        "time_range": {"start": start_ts, "end": end_ts},
        "levels": level_counts,
        "error_codes": err_count_map,
        "s3_paths": s3_paths,
        "run_ids": run_ids,
        "status_counts": {"Passed": passed, "Failed": failed},
    }

# ---------- Minimal HTTP client for Ollama ----------
def _http_post_json(url: str, payload: Dict[str, Any], timeout: int) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="ignore"))

def call_ollama(host: str, model: str, system: str, prompt: str, options=None) -> str:
    """
    Robust call to Ollama:
      - Normalize host/model & resolve tag
      - /api/chat primary, /api/generate fallback
      - Growing per-try timeout and backoff to handle cold-starts
    """
    options = options or {}
    host = normalize_host(host)
    model = normalize_model(model)
    # resolve the model to a concrete server tag (e.g., mistral -> mistral:latest)
    try:
        model = resolve_model_tag(host, model)
    except Exception:
        # non-fatal, keep requested model
        pass

    chat_url = f"{host}/api/chat"
    gen_url = f"{host}/api/generate"
    base_timeout = max(60, TIMEOUT_S)  # at least 60s per attempt

    chat_payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt}
        ],
        "stream": False,
        "options": {
                        "temperature": 0.2,
                        "num_ctx": min(DEFAULT_CTX, 4096),
                        "num_predict": 512,   # ✅ HARD STOP – prevents timeout
                        **options
        },
    }

    last_err = None
    attempts = max(RETRY, 2)
    for attempt in range(1, attempts + 1):
        try:
            per_try = int(base_timeout * (1 + 0.35 * (attempt - 1)))  # 100%, 135%, 170%, 205%...
            data = _http_post_json(chat_url, chat_payload, timeout=per_try)
            if isinstance(data, dict) and "message" in data and isinstance(data["message"], dict):
                return data["message"].get("content", "")
        except Exception as e:
            last_err = e
            time.sleep(min(4 * attempt, 15) + 0.3 * attempt)

        # Fallback to /api/generate
        try:
            gen_payload = {
                "model": model,
                "prompt": f"{system}\n\n{prompt}",
                "stream": False,
                "options": {
                                "temperature": 0.2,
                                "num_ctx": min(DEFAULT_CTX, 4096),
                                "num_predict": 512,   # ✅ HARD STOP – prevents timeout
                                **options
                            },

            }
            per_try = int(base_timeout * (1 + 0.35 * (attempt - 1)))
            data = _http_post_json(gen_url, gen_payload, timeout=per_try)
            if isinstance(data, dict) and "response" in data:
                return data["response"]
        except Exception as e:
            last_err = e
            time.sleep(min(4 * attempt, 15) + 0.3 * attempt)

    raise RuntimeError(f"Ollama call failed after {attempts} attempts: {last_err}")

# ---------- JSON handling ----------
def ensure_json(text: str) -> Dict[str, Any]:
    cleaned = text.strip()
    # Strip code fences if present
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(json)?", "", cleaned, flags=re.I).strip()
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3].strip()
    # Try direct parse
    try:
        return json.loads(cleaned)
    except Exception:
        pass
    # Try to locate a JSON object at the end
    m = re.search(r"\{[\s\S]*\}\s*$", cleaned)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass
    return {"summary": "", "key_issues": [], "recommendations": [], "metadata": {}}

# ---------- Merge logic ----------
def merge_json_summaries(json_list: List[Dict[str, Any]]) -> Dict[str, Any]:
    final = {"summary": "", "key_issues": [], "recommendations": [], "metadata": {}}
    issue_map: Dict[str, Dict[str, Any]] = {}
    rec_map: Dict[str, Dict[str, Any]] = {}
    start, end = None, None
    components, assumptions = set(), set()

    for j in json_list:
        for iss in j.get("key_issues", []):
            title = (iss.get("title") or "Unnamed Issue").strip()
            key = title.lower()
            if key not in issue_map:
                issue_map[key] = {**iss, "occurrences": iss.get("occurrences", 0), "evidence": iss.get("evidence", [])}
            else:
                issue_map[key]["occurrences"] += iss.get("occurrences", 0)
                issue_map[key]["evidence"] += iss.get("evidence", [])

        for rec in j.get("recommendations", []):
            title = (rec.get("title") or "Untitled Recommendation").strip()
            key = title.lower()
            if key not in rec_map:
                rec_map[key] = rec
            else:
                maps = set(rec_map[key].get("maps_to_issues", [])) | set(rec.get("maps_to_issues", []))
                rec_map[key]["maps_to_issues"] = sorted(maps)

        md = j.get("metadata", {})
        tr = md.get("detected_time_range", {})
        s, e = tr.get("start"), tr.get("end")
        if s and (start is None or s < start):
            start = s
        if e and (end is None or e > end):
            end = e
        components |= set(md.get("components", []))
        assumptions |= set(md.get("assumptions", []))

    final["key_issues"] = list(issue_map.values())
    final["recommendations"] = list(rec_map.values())
    final["metadata"] = {
        "detected_time_range": {"start": start, "end": end},
        "components": sorted(components),
        "assumptions": sorted(assumptions),
    }
    if json_list:
        final["summary"] = json_list[0].get("summary") or "Log analyzed across multiple chunks."
    return final

# ---------- Markdown rendering ----------
def to_markdown(report: Dict[str, Any], file_name: str, metrics: Dict[str, Any]) -> str:
    lines = []
    lines.append(f"# Log Analysis Report — {file_name}")
    lines.append("")
    lines.append(f"**Summary**: {report.get('summary','').strip()}")
    lines.append("")
    lines.append("## Run Metrics (deterministic)")
    tr = metrics.get('time_range', {})
    lines.append(f"- Time range: {tr.get('start')} → {tr.get('end')}")
    lines.append(f"- Level counts: {metrics.get('levels')}")
    lines.append(f"- Status counts: {metrics.get('status_counts')}")
    if metrics.get('error_codes'):
        lines.append(f"- Error codes: {metrics['error_codes']}")
    if metrics.get('s3_paths'):
        lines.append(f"- S3 paths: {', '.join(metrics['s3_paths'])}")
    if metrics.get('run_ids'):
        lines.append(f"- run_id(s): {', '.join(metrics['run_ids'])}")
    lines.append("")
    lines.append("## Key Issues")
    for i, iss in enumerate(report.get("key_issues", []), 1):
        title = iss.get("title", "(no title)")
        sev = iss.get("severity", "info")
        occ = iss.get("occurrences", 0)
        lines.append(f"**{i}. {title}** — _{sev}_  (occurrences: {occ})")
        ev = iss.get("evidence", [])[:5]
        if ev:
            lines.append("  - Evidence:")
            for e in ev:
                ln = e.get("line_no")
                snip = e.get("snippet", "").strip()
                lines.append(f"    - L{ln if ln is not None else '?'}: {snip[:200]}")
    lines.append("")
    lines.append("## Recommendations")
    for i, rec in enumerate(report.get("recommendations", []), 1):
        title = rec.get("title", "(no title)")
        pr = rec.get("priority", "low")
        lines.append(f"**{i}. {title}** — _{pr}_")
        if rec.get("rationale"):
            lines.append(f"  - Why: {rec['rationale']}")
        if rec.get("maps_to_issues"):
            lines.append(f"  - Related to: {', '.join(rec.get('maps_to_issues', []))}")
    lines.append("")
    lines.append("## Metadata")
    md = report.get("metadata", {})
    tr2 = md.get("detected_time_range", {})
    lines.append(f"- Detected time range: {tr2.get('start')} → {tr2.get('end')}")
    comps = md.get("components") or []
    if comps:
        lines.append(f"- Components: {', '.join(comps)}")
    assumps = md.get("assumptions") or []
    if assumps:
        lines.append(f"- Assumptions: {', '.join(assumps)}")
    return "\n".join(lines)

# ---------- File analysis ----------
def analyze_file(path: Path, host: str, model: str, outdir: Path, ctx_chars: int = 10000):
    text = read_all_text(path)
    metrics = extract_deterministic_metrics(text)

    chunks = approx_chunk(text, target_size=ctx_chars, overlap=800)
    chunk_jsons = []
    for idx, ch in enumerate(chunks, 1):
        # Inject deterministic metrics as "Facts" to reduce guesswork
        facts = json.dumps(metrics, ensure_ascii=False)
        prompt = f"""
Facts (do not contradict):
{facts}

Analyze this log CHUNK ({idx}/{len(chunks)}). Be concise and precise. Then output strict JSON.

--- BEGIN CHUNK ---
{ch}
--- END CHUNK ---
"""
        raw = call_ollama(host, model, SYSTEM_PROMPT, prompt)
        j = ensure_json(raw)
        # Attach deterministic time range if missing
        j.setdefault("metadata", {}).setdefault("detected_time_range", metrics.get("time_range", {}))
        chunk_jsons.append(j)

    combined = merge_json_summaries(chunk_jsons)

    outdir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    base = outdir / f"{path.stem}-{stamp}"
    json_path = base.with_suffix(".report.json")
    md_path = base.with_suffix(".report.md")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"file": str(path), "model": model, "host": host,
                   "metrics": metrics, "analysis": combined}, f, indent=2, ensure_ascii=False)

    md = to_markdown(combined, path.name, metrics)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md)

    return combined, metrics

# ---------- CLI ----------
def main():
    ap = argparse.ArgumentParser(description="Parse logs via your Ollama server and produce a structured report.")
    ap.add_argument("--input", required=True, help="Path to a log file or folder")
    ap.add_argument("--host", default=DEFAULT_HOST, help="Ollama base URL (e.g., http://127.0.0.1:11434)")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Model name (e.g., mistral)")
    ap.add_argument("--outdir", default="./ollama_reports", help="Output folder")
    ap.add_argument("--ctx-chars", type=int, default=10000, help="Approx chars per chunk (tune per model ctx)")
    args = ap.parse_args()

    # Normalize & ping
    args.host  = normalize_host(args.host)
    try:
        ping_ollama(args.host, timeout=10)
    except Exception as e:
        print(f"[FATAL] Ollama not reachable at {args.host}: {e}", file=sys.stderr)
        sys.exit(3)

    # Resolve model tag to one that exists on the server (e.g., mistral -> mistral:latest)
    resolved = resolve_model_tag(args.host, normalize_model(args.model))
    if resolved != args.model:
        print(f"[INFO] Model '{args.model}' not found; using closest tag '{resolved}'")
    args.model = resolved

    inp = Path(args.input)
    files = list_files(inp)
    if not files:
        print(f"No files found at {inp}", file=sys.stderr)
        sys.exit(2)

    print(f"Using Ollama host: {args.host}  |  model: {args.model}")
    outdir = Path(args.outdir)

    for f in files:
        print(f"Analyzing: {f}")
        analyze_file(f, args.host, args.model, outdir, ctx_chars=args.ctx_chars)

    print(f"Done. Reports in: {args.outdir}")

if __name__ == "__main__":
    main()