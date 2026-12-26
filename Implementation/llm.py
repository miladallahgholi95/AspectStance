"""Calls to the language model. Every accepted answer is stored, so it is paid for only once."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property

from openai import OpenAI
from tqdm import tqdm

import config

ATTEMPTS = 3


class LanguageModel:
    def __init__(self, model=config.LLM_MODEL, options=config.GENERATION):
        self.model = model
        self.options = options

    @cached_property
    def client(self):
        return OpenAI(max_retries=8)

    def ask(self, prompt, parse=str.strip):
        """Return the parsed answer. `parse` raises ValueError to reject an answer."""
        path = self._cache_path(prompt)
        if path.exists():
            return parse(path.read_text(encoding="utf-8"))

        for attempt in range(1, ATTEMPTS + 1):
            answer = self._request(prompt)
            try:
                result = parse(answer)
            except ValueError as error:
                if attempt == ATTEMPTS:
                    raise ValueError(f"{self.model} gave no valid answer: {answer!r}") from error
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(answer, encoding="utf-8")
                return result

    def ask_all(self, prompts, parse=str.strip, description="Prompts"):
        with ThreadPoolExecutor(config.MAX_WORKERS) as pool:
            answers = pool.map(lambda prompt: self.ask(prompt, parse), prompts)
            return list(tqdm(answers, total=len(prompts), desc=description))

    def _request(self, prompt):
        response = self.client.responses.create(model=self.model, input=prompt, **self.options)
        return response.output_text

    def _cache_path(self, prompt):
        request = json.dumps([self.model, self.options, prompt])
        name = hashlib.sha256(request.encode()).hexdigest()
        return config.CACHE_DIR / "answers" / f"{name}.txt"
