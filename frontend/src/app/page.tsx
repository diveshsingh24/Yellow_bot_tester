"use client";

import { useState } from "react";

type RunResult = {
  run_id: string;
  status: string;
  report_available?: boolean;
  error?: string;
};

export default function Home() {
  const [botUrl, setBotUrl] = useState("");
  const [botJson, setBotJson] = useState<File | null>(null);
  const [limit, setLimit] = useState(30);
  const [maxSteps, setMaxSteps] = useState(18);
  const [enhanceWithAi, setEnhanceWithAi] = useState(false);
  const [isRunning, setIsRunning] = useState(false);
  const [result, setResult] = useState<RunResult | null>(null);
  const [error, setError] = useState("");

  const apiBase = process.env.NEXT_PUBLIC_API_BASE_URL || "http://localhost:8000";

  async function startRun() {
    setError("");
    setResult(null);

    if (!botUrl.trim()) {
      setError("Please enter the bot URL.");
      return;
    }

    if (!botJson) {
      setError("Please upload the bot JSON file.");
      return;
    }

    setIsRunning(true);

    try {
      const formData = new FormData();
      formData.append("bot_url", botUrl);
      formData.append("limit", String(limit));
      formData.append("max_steps", String(maxSteps));
      formData.append("enhance_with_ai", String(enhanceWithAi));
      formData.append("bot_json", botJson);

      const response = await fetch(`${apiBase}/runs`, {
        method: "POST",
        body: formData,
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.error || "Run failed.");
      }

      setResult(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Something went wrong.");
    } finally {
      setIsRunning(false);
    }
  }

  const reportUrl =
    result?.run_id && result.report_available
      ? `${apiBase}/runs/${result.run_id}/report`
      : null;

  return (
    <main className="min-h-screen bg-slate-950 text-slate-100">
      <section className="mx-auto flex min-h-screen max-w-5xl flex-col justify-center px-6 py-12">
        <div className="mb-10">
          <p className="mb-3 text-sm font-medium uppercase tracking-[0.25em] text-cyan-300">
            Yellow.ai QA Automation
          </p>
          <h1 className="text-4xl font-bold tracking-tight md:text-6xl">
            Bot Test Case Generator + Runtime Explorer
          </h1>
          <p className="mt-5 max-w-3xl text-lg text-slate-300">
            Upload a Yellow.ai bot JSON and paste the live bot link. The backend
            will generate test coverage, explore reachable live paths, and create
            a downloadable Excel report.
          </p>
        </div>

        <div className="rounded-3xl border border-slate-800 bg-slate-900/70 p-6 shadow-2xl">
          <div className="grid gap-6">
            <label className="grid gap-2">
              <span className="text-sm font-semibold text-slate-200">Bot URL</span>
              <input
                value={botUrl}
                onChange={(event) => setBotUrl(event.target.value)}
                placeholder="https://cloud.yellow.ai/liveBot/..."
                className="rounded-xl border border-slate-700 bg-slate-950 px-4 py-3 text-slate-100 outline-none ring-cyan-400 transition focus:ring-2"
              />
            </label>

            <label className="grid gap-2">
              <span className="text-sm font-semibold text-slate-200">Bot JSON</span>
              <input
                type="file"
                accept=".json,application/json"
                onChange={(event) => setBotJson(event.target.files?.[0] || null)}
                className="rounded-xl border border-slate-700 bg-slate-950 px-4 py-3 text-slate-100 file:mr-4 file:rounded-lg file:border-0 file:bg-cyan-400 file:px-4 file:py-2 file:font-semibold file:text-slate-950"
              />
              {botJson && (
                <span className="text-sm text-slate-400">Selected: {botJson.name}</span>
              )}
            </label>

            <div className="grid gap-4 md:grid-cols-2">
              <label className="grid gap-2">
                <span className="text-sm font-semibold text-slate-200">
                  Target limit
                </span>
                <input
                  type="number"
                  value={limit}
                  min={1}
                  max={500}
                  onChange={(event) => setLimit(Number(event.target.value))}
                  className="rounded-xl border border-slate-700 bg-slate-950 px-4 py-3 text-slate-100 outline-none ring-cyan-400 transition focus:ring-2"
                />
              </label>

              <label className="grid gap-2">
                <span className="text-sm font-semibold text-slate-200">
                  Max steps per target
                </span>
                <input
                  type="number"
                  value={maxSteps}
                  min={3}
                  max={50}
                  onChange={(event) => setMaxSteps(Number(event.target.value))}
                  className="rounded-xl border border-slate-700 bg-slate-950 px-4 py-3 text-slate-100 outline-none ring-cyan-400 transition focus:ring-2"
                />
              </label>
            </div>

            
            <label className="flex items-center gap-3 rounded-xl border border-slate-700 bg-slate-950 px-4 py-3">
              <input
                type="checkbox"
                checked={enhanceWithAi}
                onChange={(event) => setEnhanceWithAi(event.target.checked)}
                className="h-5 w-5 accent-cyan-400"
              />
              <span>
                <span className="block font-semibold text-slate-200">
                  Enhance report with AI
                </span>
                <span className="text-sm text-slate-400">
                  Uses Gemini to add AI Summary and QA recommendations.
                </span>
              </span>
            </label>

            {error && (
              <div className="rounded-xl border border-red-500/40 bg-red-500/10 p-4 text-red-200">
                {error}
              </div>
            )}

            {result && (
              <div className="rounded-xl border border-slate-700 bg-slate-950 p-4">
                <div className="text-sm text-slate-400">Run ID</div>
                <div className="mt-1 font-mono text-sm text-cyan-300">
                  {result.run_id}
                </div>

                <div className="mt-4 text-sm text-slate-400">Status</div>
                <div className="mt-1 text-lg font-semibold">{result.status}</div>

                {reportUrl && (
                  <a
                    href={reportUrl}
                    className="mt-5 inline-flex rounded-xl bg-emerald-400 px-5 py-3 font-semibold text-slate-950 transition hover:bg-emerald-300"
                  >
                    Download Excel Report
                  </a>
                )}
              </div>
            )}

            <button
              onClick={startRun}
              disabled={isRunning}
              className="rounded-xl bg-cyan-400 px-6 py-4 text-lg font-bold text-slate-950 transition hover:bg-cyan-300 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {isRunning ? "Testing bot... this may take a while" : "Start Testing"}
            </button>
          </div>
        </div>

        <p className="mt-6 text-sm text-slate-500">
          First MVP note: this runs synchronously, so the page waits until the backend
          finishes. Next step will add live progress updates.
        </p>
      </section>
    </main>
  );
}
