"""End-to-end offline artifact refresh, using OCR checkpoints and no model calls."""
import json
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
for command in ["scripts/audit.py", "research/build_dataset.py", "scripts/offline_validate.py", "scripts/refresh_reports.py"]:
    subprocess.run([sys.executable, "-X", "utf8", str(root / command)], cwd=root, check=True)
subprocess.run([sys.executable, "-X", "utf8", str(root / "research/plot_results.py"), "--corpus",
                str(root / "docs/material_inventory.json"), "--output", str(root / "research/figures")], cwd=root, check=True)
preflight = subprocess.run([sys.executable, "-X", "utf8", str(root / "research/run_experiments.py"), "--dry-run"], cwd=root, capture_output=True, text=True, encoding="utf-8")
if preflight.returncode != 2 or "人工审核" not in preflight.stderr:
    raise RuntimeError("Expected unreviewed-dataset protection did not trigger")
(root / "research/preflight_validation.json").write_text(json.dumps({
    "command": "research/run_experiments.py --dry-run", "exit_code": preflight.returncode,
    "expected_block": True, "reason": preflight.stderr.strip(), "model_calls": 0,
    "scope": "Candidate dataset cannot be used as human gold labels"}, ensure_ascii=False, indent=2), "utf-8")
print("Offline validation artifacts complete. Real-model experiments remain pending.")
