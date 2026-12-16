import json
import os
from urllib.error import URLError
from urllib.request import Request, urlopen

GPT_MODEL = "gpt-6-luna"
BASELINES = {"qwen": "qwen3:4b-instruct", "gemma": "gemma3:4b"}
OPENAI_OUTPUT_TOKEN_LIMITS = (1000, 2200, 4000)


class OpenAIModel:
    def __init__(self, model: str = GPT_MODEL):
        from openai import OpenAI

        self.model = model
        self.client = OpenAI(timeout=40.0, max_retries=1)

    def __call__(self, instructions: str, question: str, *, json_mode: bool = False) -> str:
        options = {"text": {"format": {"type": "json_object"}}} if json_mode else {}
        for budget in OPENAI_OUTPUT_TOKEN_LIMITS:
            response = self.client.responses.create(
                model=self.model, instructions=instructions, input=question,
                max_output_tokens=budget, store=False, **options,
            )
            if response.status == "completed" and response.output_text.strip():
                return response.output_text.strip()
            if response.status != "incomplete" or getattr(response.incomplete_details, "reason", None) != "max_output_tokens":
                break
        raise RuntimeError(f"OpenAI не вернул полный текст ответа ({response.status})")


class OllamaModel:
    def __init__(self, model: str):
        self.model = model
        self.url = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/") + "/api/chat"

    def __call__(self, instructions: str, question: str) -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": instructions}, {"role": "user", "content": question}],
            "stream": False,
            "options": {
                "temperature": 0,
                "seed": 42,
                "num_predict": int(os.environ.get("FISHQA_LOCAL_TOKENS", "240")),
                "num_ctx": int(os.environ.get("FISHQA_LOCAL_CONTEXT", "8192")),
                "num_thread": int(os.environ.get("FISHQA_LOCAL_THREADS", "7")),
            },
        }
        request = Request(self.url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=180) as response:
                data = json.load(response)
        except URLError as error:
            raise RuntimeError(f"Ollama недоступна или модель {self.model} не загружена: {error}") from error
        return data["message"]["content"].strip()
