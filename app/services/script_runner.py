import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from app.config import Settings
from app.models import ScriptRunResult, SiteSnapshot


class ExecutionAgent:
    def __init__(self, settings: Settings):
        self.settings = settings

    def run(self, code: str, snapshot: SiteSnapshot, *, is_cancelled: Optional[Callable[[], bool]] = None) -> ScriptRunResult:
        with tempfile.TemporaryDirectory(prefix="open-extractor-") as temp_name:
            temp_dir = Path(temp_name)
            snapshot_path = temp_dir / "snapshot.json"
            output_path = temp_dir / "output.json"
            script_path = temp_dir / "extractor.py"

            snapshot_path.write_text(snapshot.model_dump_json(indent=2), encoding="utf-8")
            script_path.write_text(code, encoding="utf-8")

            if is_cancelled and is_cancelled():
                return ScriptRunResult(
                    ok=False,
                    stdout="",
                    stderr="",
                    data={
                        "error": "run_cancelled",
                        "reason": "Run was cancelled before script execution.",
                    },
                )

            process = subprocess.Popen(
                [sys.executable, str(script_path), str(snapshot_path), str(output_path)],
                cwd=temp_dir,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            started = time.monotonic()
            stdout = ""
            stderr = ""
            try:
                while True:
                    if is_cancelled and is_cancelled():
                        process.terminate()
                        try:
                            stdout, stderr = process.communicate(timeout=2)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            stdout, stderr = process.communicate()
                        return ScriptRunResult(
                            ok=False,
                            stdout=(stdout or "")[-5000:],
                            stderr=(stderr or "")[-5000:],
                            data={
                                "error": "run_cancelled",
                                "reason": "Run was stopped by the user.",
                            },
                        )
                    remaining = self.settings.script_timeout_seconds - (time.monotonic() - started)
                    if remaining <= 0:
                        raise subprocess.TimeoutExpired(process.args, self.settings.script_timeout_seconds)
                    try:
                        stdout, stderr = process.communicate(timeout=min(0.25, remaining))
                        break
                    except subprocess.TimeoutExpired:
                        continue
            except subprocess.TimeoutExpired as exc:
                process.kill()
                stdout, stderr = process.communicate()
                return ScriptRunResult(
                    ok=False,
                    stdout=(stdout or getattr(exc, "stdout", "") or "")[-5000:] if isinstance((stdout or getattr(exc, "stdout", "")), str) else "",
                    stderr=(stderr or getattr(exc, "stderr", "") or "")[-5000:] if isinstance((stderr or getattr(exc, "stderr", "")), str) else "",
                    data={
                        "error": "script_timeout",
                        "reason": f"Generated script exceeded {self.settings.script_timeout_seconds}s timeout.",
                        "diagnostics": {"script_head": code[:2000]},
                    },
                )

            data: Optional[Any] = None
            output_text = ""
            if output_path.exists():
                output_text = output_path.read_text(encoding="utf-8")
                try:
                    data = json.loads(output_text)
                except json.JSONDecodeError as exc:
                    data = {
                        "error": "invalid_output_json",
                        "reason": str(exc),
                        "raw_output_file": output_text[:10000],
                    }

            diagnostics = _diagnose_run(process.returncode or 0, stdout, stderr, data, output_path.exists())
            if diagnostics and isinstance(data, dict):
                data.setdefault("_diagnostics", diagnostics)
            elif diagnostics:
                data = {"result": data, "_diagnostics": diagnostics}

            return ScriptRunResult(
                ok=process.returncode == 0 and not _is_empty_extraction(data),
                stdout=(stdout or "")[-5000:],
                stderr=(stderr or "")[-5000:],
                data=data,
            )


def build_safe_fallback_script(goal: str) -> str:
    goal_json = json.dumps(goal)
    return f'''import json
import re
import sys
from bs4 import BeautifulSoup
from urllib.parse import urljoin

snapshot_path = sys.argv[1]
output_path = sys.argv[2]
goal = {goal_json}

with open(snapshot_path, "r", encoding="utf-8") as f:
    snapshot = json.load(f)

soup = BeautifulSoup(snapshot["html"], "html.parser")
title = snapshot.get("title", "")
links = snapshot.get("links", [])
apis = snapshot.get("discovered_apis", [])

headings = []
for tag in soup.select("h1, h2, h3"):
    text = re.sub(r"\\s+", " ", tag.get_text(" ", strip=True))
    if text:
        headings.append({{"level": tag.name, "text": text}})

tables = []
for table in soup.select("table")[:5]:
    rows = []
    for tr in table.select("tr")[:20]:
        cells = [re.sub(r"\\s+", " ", c.get_text(" ", strip=True)) for c in tr.select("th, td")]
        if cells:
            rows.append(cells)
    if rows:
        tables.append(rows)

items = []
price_re = re.compile(r"([$₹€£]\\s?\\d[\\d,.]*(?:\\.\\d+)?|\\d[\\d,.]*\\s?(?:USD|INR|EUR|GBP|AED|SAR))", re.I)
card_selectors = [
    "article", "li", "tr", ".product", ".product-card", ".product-item", ".item",
    ".card", ".result", ".listing", "[class*=product]", "[class*=result]", "[class*=listing]"
]
seen_cards = set()
for card in soup.select(", ".join(card_selectors))[:80]:
    text = re.sub(r"\\s+", " ", card.get_text(" ", strip=True))
    if len(text) < 3:
        continue
    sig = text[:180]
    if sig in seen_cards:
        continue
    seen_cards.add(sig)
    heading = card.select_one("h1, h2, h3, [class*=title], [class*=name], a")
    name = re.sub(r"\\s+", " ", heading.get_text(" ", strip=True)) if heading else text[:120]
    price_match = price_re.search(text)
    link_tag = card.select_one("a[href]")
    item = {{
        "name": name[:180],
        "price": price_match.group(0) if price_match else "",
        "link": urljoin(snapshot.get("final_url") or snapshot.get("requested_url") or "", link_tag.get("href")) if link_tag else "",
        "text": text[:500],
    }}
    if item["name"] or item["price"] or item["link"]:
        items.append(item)

result = {{
    "goal": goal,
    "title": title,
    "items": items[:80],
    "headings": headings[:40],
    "links": links[:40],
    "discovered_apis": apis[:40],
    "tables": tables,
    "text_sample": snapshot.get("text_sample", "")[:3000],
}}

with open(output_path, "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=2)

print(json.dumps({{"items_found": len(headings) + len(links) + len(tables), "mode": "fallback"}}, indent=2))
'''



def _is_empty_extraction(data: Any) -> bool:
    if data is None:
        return True
    if isinstance(data, list):
        return len(data) == 0
    if isinstance(data, dict):
        if data.get("error"):
            return True
        for key in ["items", "rows", "data", "results", "records"]:
            value = data.get(key)
            if isinstance(value, list):
                return len(value) == 0
        meaningful = [k for k, v in data.items() if not k.startswith("_") and v not in (None, "", [], {})]
        return len(meaningful) == 0
    return False


def _diagnose_run(returncode: int, stdout: str, stderr: str, data: Any, has_output: bool) -> Dict[str, Any]:
    stderr_l = (stderr or "").lower()
    stdout_l = (stdout or "").lower()
    diagnostics: Dict[str, Any] = {}
    if returncode != 0:
        diagnostics["error_type"] = "script_runtime_error"
        if "syntaxerror" in stderr_l:
            diagnostics["error_type"] = "script_syntax_error"
        elif "modulenotfounderror" in stderr_l or "importerror" in stderr_l:
            diagnostics["error_type"] = "missing_import"
        elif "keyerror" in stderr_l:
            diagnostics["error_type"] = "snapshot_shape_mismatch"
        elif "timeout" in stderr_l or "timeout" in stdout_l:
            diagnostics["error_type"] = "network_or_script_timeout"
    if not has_output:
        diagnostics["missing_output_json"] = True
        diagnostics.setdefault("error_type", "missing_output")
    if _is_empty_extraction(data):
        diagnostics["empty_extraction"] = True
        diagnostics.setdefault("error_type", "empty_extraction")
    if stderr:
        diagnostics["stderr_tail"] = stderr[-2000:]
    if stdout:
        diagnostics["stdout_tail"] = stdout[-2000:]
    return diagnostics
