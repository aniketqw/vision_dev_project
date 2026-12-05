"""
diagnosis/server_utils.py
==================
vLLM server health polling — identical to v2, isolated here as its own module.
"""
import time
import urllib.error
import urllib.request

from ..log import logger


def wait_for_server(port: int, timeout: int = 300, poll_interval: int = 5) -> bool:
    """
    Poll http://localhost:{port}/health (vLLM) or /v1/models (any OpenAI-compatible server, e.g. Ollama) until HTTP 200.
    Prints a live countdown. Returns True if ready, False if timed out.
    """
    urls     = [f"http://localhost:{port}/health", f"http://localhost:{port}/v1/models"]
    deadline = time.time() + timeout
    attempt  = 0

    print(f"\n⏳ Waiting for vLLM server on port {port} (timeout={timeout}s)…")
    while time.time() < deadline:
        attempt += 1
        for url in urls:
            try:
                with urllib.request.urlopen(url, timeout=3) as resp:
                    if resp.status == 200:
                        print(f"✅ Server ready (after ~{attempt * poll_interval}s)\n")
                        logger.info("LLM server is ready.")
                        return True
            except Exception:
                pass
        else:
            remaining = int(deadline - time.time())
            print(
                f"   not ready yet — retrying in {poll_interval}s "
                f"(~{remaining}s remaining) …",
                end="\r", flush=True,
            )
            time.sleep(poll_interval)

    print(f"\n❌ Server did not become ready within {timeout}s.")
    logger.error("vLLM server readiness timeout.")
    return False
