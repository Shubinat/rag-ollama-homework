"""Small Ollama HTTP client; Python standard library only."""
import json
import urllib.error
import urllib.request


class OllamaError(RuntimeError):
    """The inference service did not return a usable response."""


class Ollama:
    def __init__(self, base_url, model, timeout=180, threads=2):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.threads = threads

    def request(self, path, body=None):
        data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}{path}", data=data,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            detail = error.read(2048).decode("utf-8", "replace")
            raise OllamaError(f"Ollama HTTP {error.code}: {detail}") from error
        except (urllib.error.URLError, OSError, ValueError) as error:
            raise OllamaError(f"Ollama недоступна на {self.base_url}: {error}") from error

    def chat(self, messages, *, temperature=0, seed=42, tokens=220, keep_alive=0):
        response = self.request("/api/chat", {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "keep_alive": keep_alive,
            "options": {
                "num_ctx": 2048, "num_predict": tokens, "temperature": temperature,
                "num_thread": self.threads, "seed": seed,
            },
        })
        text = response.get("message", {}).get("content", "").strip()
        if not text:
            raise OllamaError("Модель вернула пустой ответ.")
        return text
