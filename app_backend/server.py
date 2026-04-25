from __future__ import annotations

import json
import shutil
import subprocess
import uuid
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "runs"
RUNS_DIR.mkdir(exist_ok=True)

app = FastAPI(title="Yellow Bot Tester API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def run_dir(run_id: str) -> Path:
    return RUNS_DIR / run_id


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/runs")
async def create_run(
    bot_url: str = Form(...),
    limit: int = Form(30),
    max_steps: int = Form(18),
    bot_json: UploadFile = File(...),
):
    run_id = f"run-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    out = run_dir(run_id)
    out.mkdir(parents=True, exist_ok=True)

    bot_json_path = out / "bot.json"
    with bot_json_path.open("wb") as f:
        shutil.copyfileobj(bot_json.file, f)

    status_path = out / "status.json"
    status_path.write_text(
        json.dumps(
            {
                "run_id": run_id,
                "status": "running",
                "bot_url": bot_url,
                "limit": limit,
                "max_steps": max_steps,
                "started_at": datetime.now().isoformat(),
            },
            indent=2,
        )
    )

    # Run synchronously for first MVP. Later we will move this to background worker/SSE.
    try:
        subprocess.run(
            [
                "uv",
                "run",
                "python",
                "-m",
                "yellowtest.explore.explorer",
                "-b",
                str(bot_json_path),
                "-u",
                bot_url,
                "--out",
                str(out / "discovered-paths.yaml"),
                "--jsonl",
                str(out / "raw-exploration.jsonl"),
                "--plan-out",
                str(out / "discovered-runnable.yaml"),
                "--limit",
                str(limit),
                "--max-steps",
                str(max_steps),
            ],
            cwd=ROOT,
            check=False,
        )

        # Copy discovered outputs to standard reports location temporarily
        # so existing final report builder can be reused.
        reports_dir = ROOT / "reports"
        reports_dir.mkdir(exist_ok=True)
        shutil.copyfile(out / "discovered-paths.yaml", reports_dir / "discovered-paths.yaml")
        shutil.copyfile(out / "raw-exploration.jsonl", reports_dir / "raw-exploration.jsonl")
        shutil.copyfile(out / "discovered-runnable.yaml", reports_dir / "discovered-runnable.yaml")

        subprocess.run(
            [
                "uv",
                "run",
                "--with",
                "openpyxl",
                "python",
                "scripts/build_final_qa_report.py",
            ],
            cwd=ROOT,
            check=False,
        )

        if (reports_dir / "final-qa-report.xlsx").exists():
            shutil.copyfile(reports_dir / "final-qa-report.xlsx", out / "final-qa-report.xlsx")

        status = {
            "run_id": run_id,
            "status": "completed",
            "bot_url": bot_url,
            "limit": limit,
            "max_steps": max_steps,
            "completed_at": datetime.now().isoformat(),
            "report_available": (out / "final-qa-report.xlsx").exists(),
        }
        status_path.write_text(json.dumps(status, indent=2))
        return status

    except Exception as e:
        status = {
            "run_id": run_id,
            "status": "failed",
            "error": str(e),
            "completed_at": datetime.now().isoformat(),
        }
        status_path.write_text(json.dumps(status, indent=2))
        return JSONResponse(status_code=500, content=status)


@app.get("/runs/{run_id}")
def get_run(run_id: str):
    status_path = run_dir(run_id) / "status.json"
    if not status_path.exists():
        return JSONResponse(status_code=404, content={"error": "run not found"})
    return json.loads(status_path.read_text())


@app.get("/runs/{run_id}/report")
def download_report(run_id: str):
    report_path = run_dir(run_id) / "final-qa-report.xlsx"
    if not report_path.exists():
        return JSONResponse(status_code=404, content={"error": "report not found"})
    return FileResponse(
        report_path,
        filename=f"{run_id}-final-qa-report.xlsx",
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
