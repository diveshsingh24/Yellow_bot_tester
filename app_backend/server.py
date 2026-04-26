from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import uuid
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

load_dotenv()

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


def write_status(out: Path, data: dict) -> None:
    (out / "status.json").write_text(json.dumps(data, indent=2), encoding="utf-8")


def read_status(out: Path) -> dict:
    status_path = out / "status.json"
    if not status_path.exists():
        return {}
    return json.loads(status_path.read_text(encoding="utf-8"))


def append_event(out: Path, event: dict) -> None:
    event = {
        "ts": datetime.now().isoformat(),
        **event,
    }
    with (out / "events.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")


def run_job(
    *,
    run_id: str,
    bot_url: str,
    limit: int,
    max_steps: int,
    enhance_with_ai: bool,
) -> None:
    out = run_dir(run_id)
    bot_json_path = out / "bot.json"

    status = {
        "run_id": run_id,
        "status": "running",
        "bot_url": bot_url,
        "limit": limit,
        "max_steps": max_steps,
        "enhance_with_ai": enhance_with_ai,
        "started_at": datetime.now().isoformat(),
        "report_available": False,
        "message": "Explorer started",
    }
    write_status(out, status)

    try:
        discovered = out / "discovered-paths.yaml"
        raw = out / "raw-exploration.jsonl"
        runnable = out / "discovered-runnable.yaml"
        report_path = out / "final-qa-report.xlsx"

        explorer_cmd = [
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
            str(discovered),
            "--jsonl",
            str(raw),
            "--plan-out",
            str(runnable),
            "--limit",
            str(limit),
            "--max-steps",
            str(max_steps),
        ]

        append_event(out, {"type": "log", "message": "Running runtime explorer..."})

        proc = subprocess.Popen(
            explorer_cmd,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=os.environ.copy(),
        )

        assert proc.stdout is not None

        for line in proc.stdout:
            line = line.rstrip()
            append_event(out, {"type": "log", "message": line})

            current = read_status(out) or status

            if line.startswith("[") and "Exploring:" in line:
                current["message"] = line
                write_status(out, current)

            if line.startswith("Reached:"):
                current["summary_line"] = line
                current["message"] = "Explorer completed. Building report..."
                write_status(out, current)

        code = proc.wait()
        append_event(out, {"type": "log", "message": f"Explorer exited with code {code}"})

        report_cmd = [
            "uv",
            "run",
            "--with",
            "openpyxl",
            "--with",
            "google-genai",
            "--with",
            "python-dotenv",
            "python",
            "scripts/build_run_report.py",
            "--bot-json",
            str(bot_json_path),
            "--discovered",
            str(discovered),
            "--out",
            str(report_path),
        ]

        if enhance_with_ai:
            report_cmd.append("--enhance-with-ai")

        append_event(
            out,
            {
                "type": "log",
                "message": (
                    "Building Excel report with Gemini enhancement..."
                    if enhance_with_ai
                    else "Building Excel report..."
                ),
            },
        )

        report_proc = subprocess.run(
            report_cmd,
            cwd=ROOT,
            text=True,
            capture_output=True,
            env=os.environ.copy(),
        )

        if report_proc.stdout:
            for line in report_proc.stdout.splitlines():
                append_event(out, {"type": "log", "message": line})

        if report_proc.stderr:
            for line in report_proc.stderr.splitlines():
                append_event(out, {"type": "log", "message": line})

        completed_status = {
            **(read_status(out) or status),
            "status": "completed" if report_path.exists() else "failed",
            "completed_at": datetime.now().isoformat(),
            "report_available": report_path.exists(),
            "message": "Completed" if report_path.exists() else "Report generation failed",
        }
        write_status(out, completed_status)

    except Exception as e:
        failed_status = {
            **(read_status(out) or status),
            "status": "failed",
            "error": f"{type(e).__name__}: {e}",
            "completed_at": datetime.now().isoformat(),
            "report_available": False,
            "message": "Failed",
        }
        append_event(out, {"type": "error", "message": failed_status["error"]})
        write_status(out, failed_status)


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/runs")
async def create_run(
    bot_url: str = Form(...),
    limit: int = Form(30),
    max_steps: int = Form(18),
    enhance_with_ai: bool = Form(False),
    bot_json: UploadFile = File(...),
):
    run_id = f"run-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    out = run_dir(run_id)
    out.mkdir(parents=True, exist_ok=True)

    bot_json_path = out / "bot.json"
    with bot_json_path.open("wb") as f:
        shutil.copyfileobj(bot_json.file, f)

    initial_status = {
        "run_id": run_id,
        "status": "queued",
        "bot_url": bot_url,
        "limit": limit,
        "max_steps": max_steps,
        "enhance_with_ai": enhance_with_ai,
        "created_at": datetime.now().isoformat(),
        "report_available": False,
        "message": "Queued",
    }

    write_status(out, initial_status)
    append_event(out, {"type": "log", "message": "Run queued"})

    thread = threading.Thread(
        target=run_job,
        kwargs={
            "run_id": run_id,
            "bot_url": bot_url,
            "limit": limit,
            "max_steps": max_steps,
            "enhance_with_ai": enhance_with_ai,
        },
        daemon=True,
    )
    thread.start()

    return initial_status


@app.get("/runs/{run_id}")
def get_run(run_id: str):
    status_path = run_dir(run_id) / "status.json"
    if not status_path.exists():
        return JSONResponse(status_code=404, content={"error": "run not found"})
    return json.loads(status_path.read_text(encoding="utf-8"))


@app.get("/runs/{run_id}/events")
def get_run_events(run_id: str, limit: int = 300):
    events_path = run_dir(run_id) / "events.jsonl"
    if not events_path.exists():
        return {"events": []}

    lines = events_path.read_text(encoding="utf-8").splitlines()[-limit:]
    events = []

    for line in lines:
        try:
            events.append(json.loads(line))
        except Exception:
            pass

    return {"events": events}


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
