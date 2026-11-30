"""A small local LLM used for bounded choices by both agent roles."""

import json
import os
import socket
import subprocess
import tempfile
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

from .install import RUNTIME, WEIGHTS


class ModelError(RuntimeError):
    pass


class LocalModel:
    def __enter__(self):
        binary, checkpoint = RUNTIME / "llama-server.exe", RUNTIME / WEIGHTS
        if not binary.is_file() or not checkpoint.is_file():
            raise ModelError("run python -m pa3.install to install the local model")
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        self.base = f"http://127.0.0.1:{port}"
        self.opener = build_opener(ProxyHandler({}))
        self.log = tempfile.TemporaryFile()
        try:
            self.process = subprocess.Popen(
                [str(binary), "-m", str(checkpoint), "--host", "127.0.0.1", "--port", str(port),
                 "-c", "4096", "-t", str(min(os.cpu_count() or 1, 4)), "-ngl", "0", "-np", "1"],
                cwd=RUNTIME, stdout=self.log, stderr=self.log,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError as exc:
            self.log.close()
            raise ModelError("cannot start llama-server") from exc
        try:
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline and self.process.poll() is None:
                try:
                    with self.opener.open(self.base + "/health", timeout=0.5) as response:
                        if json.load(response).get("status") == "ok":
                            return self
                except (URLError, TimeoutError):
                    time.sleep(0.15)
            self.log.seek(0)
            detail = self.log.read()[-700:].decode("utf-8", errors="replace").strip()
            raise ModelError("llama-server did not become healthy. " + detail)
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *_):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.log.close()

    def choose(self, system, data, choices):
        # Escape control-token delimiters in data before building the raw Qwen turn.
        payload = data.replace("<", "\\u003c")
        prompt = (f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n"
                  f"{payload}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        grammar = "root ::= " + " | ".join(json.dumps(choice) for choice in choices)
        request = Request(self.base + "/completion", method="POST",
                          headers={"Content-Type": "application/json"},
                          data=json.dumps({"prompt": prompt, "grammar": grammar,
                                           "n_predict": 12, "temperature": 0, "seed": 42}).encode())
        try:
            with self.opener.open(request, timeout=20) as response:
                result = json.load(response)["content"].strip()
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise ModelError("invalid or unavailable local model response") from exc
        if result not in choices:
            raise ModelError("local model output violates the choice contract")
        return result
