"""Meeting summaries and auto-save.

Two backends, chosen in your .env file (never in code, never on GitHub):
  SUMMARY_BACKEND=ollama   local model, no key, nothing leaves your PC (default)
  SUMMARY_BACKEND=gemini   Google Gemini, needs GEMINI_API_KEY
  SUMMARY_BACKEND=none     only save the transcript

Install:  pip install requests python-dotenv
Run this file to test the summarizer on a short fake meeting.

Setup: create a file named .env next to main.py (it must NOT be committed;
add the line ".env" to your .gitignore) containing:

    SUMMARY_BACKEND=gemini
    GEMINI_API_KEY=paste-your-key-here
    # GEMINI_MODEL=gemini-flash-lite-latest
    # OLLAMA_MODEL=llama3.1:8b

Get a Gemini key at https://aistudio.google.com/apikey
"""
import datetime
import json
import os
import re
from pathlib import Path

import requests

try:
    from dotenv import load_dotenv
    load_dotenv()            # reads the .env file next to where you run the app
except ImportError:
    pass

MEETINGS_DIR = Path(__file__).parent / "meetings"
TIMEOUT_SECONDS = 180

PROMPT = """You are a meeting assistant. Below is a transcript of a meeting.
"Me" is the person using the app; "Others" is everyone else, mixed together.
The transcript was made by speech recognition, so it may contain mistakes.

Return ONLY a JSON object with exactly these keys:
{
  "summary": "3-5 sentence overview",
  "key_points": ["short bullet", ...],
  "decisions": ["decision made", ...],
  "action_items": [{"task": "...", "owner": "name or Unknown", "due": "date or None"}]
}
Use empty lists when there is nothing for a section. Do not invent anything
that is not in the transcript.

TRANSCRIPT:
"""


class SummaryError(Exception):
    """A problem with a readable message, safe to show in the overlay."""


# ---------- settings (read each time, so editing .env just needs a restart) ----------

def _backend():
    return os.environ.get("SUMMARY_BACKEND", "ollama").strip().lower()


def _gemini_key():
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise SummaryError(
            "No Gemini key found. Add GEMINI_API_KEY=... to your .env file "
            "(see .env.example), then restart the app.")
    return key


# ---------- backends ----------

def _ask_ollama(prompt):
    url = os.environ.get("OLLAMA_URL", "http://localhost:11434").rstrip("/")
    model = os.environ.get("OLLAMA_MODEL", "llama3.1:8b")
    ctx = int(os.environ.get("OLLAMA_NUM_CTX", "8192"))
    try:
        r = requests.post(f"{url}/api/chat", timeout=TIMEOUT_SECONDS, json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "format": "json",
            "stream": False,
            "options": {"num_ctx": ctx, "temperature": 0.2},
        })
    except requests.ConnectionError:
        raise SummaryError(
            "Can't reach Ollama. Install it from ollama.com, start it, and run "
            f"'ollama pull {model}'.")
    if r.status_code == 404:
        raise SummaryError(f"Ollama doesn't have '{model}'. Run: ollama pull {model}")
    if not r.ok:
        raise SummaryError(f"Ollama error {r.status_code}: {r.text[:200]}")
    return r.json()["message"]["content"]


def _ask_gemini(prompt):
    key = _gemini_key()
    # "-latest" aliases follow Google's current Flash-Lite. Change in .env if needed.
    model = os.environ.get("GEMINI_MODEL", "gemini-flash-lite-latest")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    try:
        r = requests.post(
            url, timeout=TIMEOUT_SECONDS,
            headers={"x-goog-api-key": key},      # header, so the key isn't in the URL
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"responseMimeType": "application/json",
                                     "temperature": 0.2},
            })
    except requests.RequestException as e:
        raise SummaryError(f"Couldn't reach Gemini: {e}")
    if r.status_code in (400, 403):
        raise SummaryError("Gemini rejected the request. Check that your API key "
                           f"is valid and the model '{model}' exists. ({r.status_code})")
    if r.status_code == 404:
        raise SummaryError(f"Gemini model '{model}' not found. Set GEMINI_MODEL in .env "
                           "to a model listed in Google AI Studio.")
    if r.status_code == 429:
        raise SummaryError("Gemini free-tier limit reached. Wait a minute and try again.")
    if not r.ok:
        raise SummaryError(f"Gemini error {r.status_code}: {r.text[:200]}")
    try:
        return r.json()["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError):
        raise SummaryError("Gemini returned no text (the content may have been blocked).")


# ---------- public functions ----------

def _parse_json(text):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        raise SummaryError("The model didn't return valid JSON. Try again.")
    if not isinstance(data, dict):
        raise SummaryError("The model returned an unexpected format. Try again.")
    return data


def summarize(transcript):
    """Send the transcript to the chosen backend. Returns a dict."""
    backend = _backend()
    if backend == "none":
        raise SummaryError("Summaries are turned off (SUMMARY_BACKEND=none). "
                           "The transcript was still saved.")
    if backend == "ollama":
        raw = _ask_ollama(PROMPT + transcript)
    elif backend == "gemini":
        raw = _ask_gemini(PROMPT + transcript)
    else:
        raise SummaryError(f"Unknown SUMMARY_BACKEND '{backend}'. "
                           "Use ollama, gemini or none.")
    return _parse_json(raw)


def transcript_text(lines):
    """lines = [(datetime, speaker, text), ...]"""
    return "\n".join(f"[{t:%H:%M:%S}] {who}: {text}" for t, who, text in lines)


def to_markdown(data):
    def bullets(items):
        return "\n".join(f"- {i}" for i in items) if items else "- None"

    actions = []
    for a in data.get("action_items") or []:
        if isinstance(a, dict):
            actions.append(f"**{a.get('task', '?')}** (owner: {a.get('owner', 'Unknown')}, "
                           f"due: {a.get('due', 'None')})")
        else:
            actions.append(str(a))

    return (f"## Summary\n{data.get('summary', 'None')}\n\n"
            f"## Key points\n{bullets(data.get('key_points'))}\n\n"
            f"## Decisions\n{bullets(data.get('decisions'))}\n\n"
            f"## Action items\n{bullets(actions)}\n")


def save_meeting(lines, summary_md=None, started=None, path=None):
    """Write the meeting to meetings/<date>_<time>.md. Returns the file path.
    Call once with just the transcript (so nothing is lost), then again with
    the summary and the same path to add it."""
    started = started or datetime.datetime.now()
    MEETINGS_DIR.mkdir(exist_ok=True)
    path = Path(path) if path else MEETINGS_DIR / f"{started:%Y-%m-%d_%H%M}.md"

    parts = [f"# Meeting {started:%Y-%m-%d %H:%M}\n"]
    if summary_md:
        parts.append(summary_md)
    parts.append("## Transcript\n" + transcript_text(lines).replace("\n", "\n\n") + "\n")
    path.write_text("\n".join(parts), encoding="utf-8")
    return path


if __name__ == "__main__":
    demo = [
        (datetime.datetime.now(), "Others", "Sara, please send the budget report by Friday."),
        (datetime.datetime.now(), "Me", "Sure, I'll send it Thursday. We agreed to move the launch to next month."),
    ]
    print(f"Backend: {_backend()}")
    try:
        md = to_markdown(summarize(transcript_text(demo)))
        print(md)
        print("Saved to:", save_meeting(demo, md))
    except SummaryError as e:
        print("Problem:", e)