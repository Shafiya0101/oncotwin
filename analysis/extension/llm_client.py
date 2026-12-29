"""Minimal, cached, resumable Claude client for the LLM experiments.

* The API key is read ONLY from the ANTHROPIC_API_KEY environment variable (never from a file).
* Every call is cached in a JSONL file (key = hash of model, system, user, temperature, sample), so a crash,
  a rate-limit or Ctrl-C costs nothing: re-run the same command and it continues where it stopped.
* mock=True replaces the API with a local function so the whole pipeline can be tested for free.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def extract_json(text: str):
    """First JSON object in a model reply (tolerates ```json fences and surrounding words)."""
    if not text:
        return None
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


class LLMClient:
    def __init__(self, model: str, cache_path, temperature: float = 0.0, max_tokens: int = 600,
                 workers: int = 4, mock_fn=None, retries: int = 6, provider: str = "anthropic"):
        self.provider, self.use_temp = provider, True
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens
        self.workers, self.mock_fn, self.retries = workers, mock_fn, retries
        self.path = Path(cache_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.cache = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    d = json.loads(line)
                    self.cache[d["key"]] = d["text"]
                except (json.JSONDecodeError, KeyError):
                    pass
        self.n_api_calls = 0
        self._client = None
        if mock_fn is None and provider == "openai":
            key = os.environ.get("OPENAI_API_KEY")
            if not key:
                raise SystemExit("OPENAI_API_KEY is not set.\n  Windows cmd:  set OPENAI_API_KEY=your-key-here\n"
                                 "Or test the pipeline for free with --mock.")
            import openai
            self._client = openai.OpenAI(api_key=key)
        elif mock_fn is None:
            key = os.environ.get("ANTHROPIC_API_KEY")
            if not key:
                raise SystemExit("ANTHROPIC_API_KEY is not set.\n  Windows cmd:  set ANTHROPIC_API_KEY=your-key-here\n"
                                 "Get a key from console.anthropic.com (a Claude chat subscription is NOT an API key). "
                                 "Or test the pipeline for free with --mock.")
            import anthropic
            self._client = anthropic.Anthropic(api_key=key)

    def _key(self, system, user, sample):
        raw = json.dumps([self.model, system, user, self.temperature, sample], ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def complete(self, system: str, user: str, sample: int = 0) -> str:
        k = self._key(system, user, sample)
        with self.lock:
            if k in self.cache:
                return self.cache[k]
        if self.mock_fn is not None:
            text = self.mock_fn(system, user)
        else:
            text = self._call(system, user)
        with self.lock:
            self.cache[k] = text
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"key": k, "model": self.model, "text": text}, ensure_ascii=False) + "\n")
        return text

    def _call_openai(self, system, user):
        import openai
        delay = 2.0
        for attempt in range(self.retries):
            try:
                kw = dict(model=self.model, max_completion_tokens=max(self.max_tokens, 3000),   # reasoning models spend tokens thinking
                          messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
                if self.use_temp:
                    kw["temperature"] = self.temperature
                r = self._client.chat.completions.create(**kw)
                self.n_api_calls += 1
                return r.choices[0].message.content or ""
            except (openai.RateLimitError, openai.APIConnectionError, openai.InternalServerError):
                if attempt == self.retries - 1:
                    raise
                time.sleep(delay); delay = min(delay * 2, 60)
            except openai.BadRequestError as e:
                if "temperature" in kw and "temperature" in str(e).lower():   # kw, not self.use_temp: other threads may have switched it already
                    self.use_temp = False      # this model only accepts its default temperature
                    print("  note: this model rejected temperature; using the API default", flush=True)
                    continue
                raise

    def _call(self, system, user):
        if self.provider == "openai":
            return self._call_openai(system, user)
        import anthropic
        delay = 2.0
        for attempt in range(self.retries):
            try:
                r = self._client.messages.create(model=self.model, max_tokens=self.max_tokens, temperature=self.temperature,
                                                 system=system, messages=[{"role": "user", "content": user}])
                self.n_api_calls += 1
                return "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
            except (anthropic.RateLimitError, anthropic.APIConnectionError, anthropic.InternalServerError) as e:
                if attempt == self.retries - 1:
                    raise
                time.sleep(delay); delay = min(delay * 2, 60)
            except anthropic.BadRequestError as e:   # e.g. a model that does not accept `temperature`
                if "temperature" in str(e).lower() and attempt == 0:
                    self.temperature = 1.0  # fall back to the default and say so
                    print("  note: this model rejected temperature; using the API default", flush=True)
                    continue
                raise

    def complete_many(self, jobs, progress_every: int = 50):
        """jobs: list of (system, user, sample). Returns texts in the same order."""
        out = [None] * len(jobs)
        done = [0]

        def run(i):
            s, u, k = jobs[i]
            out[i] = self.complete(s, u, k)
            done[0] += 1
            if done[0] % progress_every == 0:
                print(f"    {done[0]}/{len(jobs)} calls done", flush=True)
        with ThreadPoolExecutor(self.workers) as ex:
            list(ex.map(run, range(len(jobs))))
        return out
