# yellow-bot-tester

End-to-end tester for Yellow.ai bots. Parses a bot JSON export into a graph,
generates a YAML test plan (deterministic rules + LLM-augmented utterances),
then drives a live bot with Playwright and produces xlsx + html reports.

## Install

    uv sync
    uv run playwright install chromium
    cp .env.example .env   # then fill in keys + bot URL

## Commands

    yellowtest generate --bot-json ./dhlThailand.json --out ./plans/dhl.yaml
    yellowtest run --plan ./plans/dhl.yaml --bot-url "$BOT_URL"
    yellowtest report --run ./reports/<timestamp>

## LLM config

Set `LLM_PROVIDER` in `.env` to `gemini` (default) or `groq`. The generator
uses the LLM only for utterance paraphrasing and cross-journey scenarios —
parsing and test execution are fully deterministic.