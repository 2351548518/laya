"""System One HTTP transport shared by the framework adapters."""

import json
from typing import Any, Dict, Optional
import urllib.error
import urllib.parse
import urllib.request

from .decision_responses import malformed
from .request_options import predict_kwargs, router_kwargs


class _SameOriginRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Restrict redirects to the request's scheme, host and effective port."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        old = urllib.parse.urlsplit(req.full_url)
        new = urllib.parse.urlsplit(newurl)
        old_port = old.port or (443 if old.scheme.lower() == "https" else 80)
        new_port = new.port or (443 if new.scheme.lower() == "https" else 80)
        # The destination must be unchanged before urllib copies bearer headers.
        # 先验证跳转目标仍为同一源，再由 urllib 转发 Bearer 请求头。
        if (old.scheme.lower(), (old.hostname or "").lower(), old_port) != (
            new.scheme.lower(), (new.hostname or "").lower(), new_port
        ):
            raise urllib.error.URLError("refusing cross-origin or HTTPS-downgrade redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def request_decision(
    base_url: str,
    state: Any,
    questions: Dict[str, Any],
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    timeout: float = 10.0,
    max_len: Optional[int] = None,
    head_max_len: Optional[int] = None,
    lang: Optional[str] = None,
    min_confidence: Optional[float] = None,
    task: Optional[str] = None,
    lang_guess: Optional[str] = None,
    *,
    validate_envelope: bool = True,
) -> Any:
    """Send one decision request to the caller's inference service."""
    url = base_url.rstrip("/")
    if not url.endswith("/v1/systemone"):
        url = f"{url}/v1/systemone"
    payload = {"state": state, "questions": questions}
    # Serialize the same supplied controls that the local runner reads.
    # HTTP 请求与本地推理复用同一套参数规则。
    payload.update(predict_kwargs(model, max_len, head_max_len, lang, min_confidence))
    payload.update(router_kwargs(task, lang_guess))
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    opener = urllib.request.build_opener(_SameOriginRedirectHandler())
    try:
        with opener.open(req, timeout=timeout) as response:
            parsed = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Laya server error {exc.code}: {body}") from exc
    except Exception as exc:
        raise RuntimeError(f"Failed to connect to Laya server at {url}: {exc}") from exc

    # The tool selector reads the raw envelope so it can apply its existing fallback policy.
    # 工具选择器保留原始响应结构，由自身判断是否启用回退工具。
    if validate_envelope:
        where = f"Laya server at {url}"
        if not isinstance(parsed, dict):
            raise malformed(where, f"expected a JSON object, got {type(parsed).__name__}")
        if "answers" in parsed and not isinstance(parsed["answers"], dict):
            raise malformed(where, f"'answers' must be a JSON object, got {type(parsed['answers']).__name__}")
    return parsed
