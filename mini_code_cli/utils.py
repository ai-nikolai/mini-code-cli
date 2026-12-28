import json
import time

#: The HTTP client is a stdlib-only ``urllib`` shim. It mirrors the small
#: slice of the ``requests`` API this module uses -- ``get``, ``post``,
#: ``exceptions.RequestException`` and a response object with ``status_code``,
#: ``text``, ``json()`` and ``raise_for_status()`` -- so mini-code has no
#: required third-party dependency. It started as the fallback for bare
#: benchmark images; it is now the only path.
import os
import queue
import socket
import ssl
import threading
import urllib.error
import urllib.request
from contextlib import closing

def _ssl_ca_candidates():
    seen = set()
    candidates = []
    def add(path):
        if not path:
            return
        path = os.path.expanduser(str(path))
        if path not in seen:
            seen.add(path)
            candidates.append(path)
    for env in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
        add(os.environ.get(env))
    try:
        import certifi
        add(certifi.where())
    except Exception:
        pass
    try:
        paths = ssl.get_default_verify_paths()
        add(paths.cafile)
        add(paths.capath)
    except Exception:
        pass
    for path in (
        "/etc/ssl/cert.pem",
        "/etc/ssl/certs/ca-certificates.crt",
        "/etc/pki/tls/certs/ca-bundle.crt",
        "/etc/ssl/certs",
        "/opt/homebrew/etc/openssl@3/cert.pem",
        "/opt/homebrew/etc/ca-certificates/cert.pem",
        "/opt/homebrew/etc/openssl@1.1/cert.pem",
        "/usr/local/etc/openssl@3/cert.pem",
        "/usr/local/etc/openssl@1.1/cert.pem",
        "/usr/local/etc/ca-certificates/cert.pem",
    ):
        add(path)
    return candidates


_SSL_CONTEXT = None


def _ssl_context():
    """Shared verified TLS context with fallbacks for frozen/macOS builds.

    PyInstaller bundles do not always inherit the interpreter's CA bundle
    path, which leads to ``CERTIFICATE_VERIFY_FAILED: unable to get local
    issuer certificate``. Load system/certifi/env CA bundles explicitly.
    """
    global _SSL_CONTEXT
    if _SSL_CONTEXT is not None:
        return _SSL_CONTEXT
    context = ssl.create_default_context()
    for candidate in _ssl_ca_candidates():
        try:
            if os.path.isfile(candidate):
                context.load_verify_locations(cafile=candidate)
            elif os.path.isdir(candidate):
                context.load_verify_locations(capath=candidate)
            else:
                continue
            if context.get_ca_certs():
                break
        except (OSError, ssl.SSLError):
            continue
    _SSL_CONTEXT = context
    return context


class RequestException(Exception):
    """Stand-in for ``requests.exceptions.RequestException``."""


class LLMCancelled(Exception):
    """Raised when the active transport cancel_check fires mid-request."""

class _Response:
    """The slice of ``requests.Response`` this module relies on."""

    def __init__(self, status_code, body):
        self.status_code = status_code
        self._body = body

    @property
    def text(self):
        return self._body.decode("utf-8", "replace")

    def json(self):
        return json.loads(self.text)

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RequestException(
                f"{self.status_code} error for {self.url}")

def _request(method, url, headers=None, payload=None, timeout=None):
    data = None
    prepared_headers = dict(headers or {})
    if payload is not None:
        # NB: keep this parameter off the name `json` -- that would shadow
        # the module imported at the top of this file.
        data = json.dumps(payload).encode("utf-8")
        prepared_headers.setdefault("Content-Type", "application/json")
    request = urllib.request.Request(url, data=data,
                                     headers=prepared_headers, method=method)
    try:
        with urllib.request.urlopen(
                request, timeout=timeout,
                context=(_ssl_context()
                         if request.full_url.lower().startswith("https://")
                         else None)) as handle:
            response = _Response(handle.status, handle.read())
    except urllib.error.HTTPError as error:
        # An HTTP status is a *response*, not a transport failure: the caller
        # reports the body, so hand back what the server said.
        body = error.read() if hasattr(error, "read") else b""
        response = _Response(error.code, body)
    except (urllib.error.URLError, socket.timeout, TimeoutError, OSError) as error:
        raise RequestException(str(error)) from error
    response.url = url
    return response

class _Exceptions:
    RequestException = RequestException

class _RequestsShim:
    """Namespace mirroring the parts of `requests` used in this module."""

    exceptions = _Exceptions

    @staticmethod
    def get(url, headers=None, timeout=None):
        return _request("GET", url, headers=headers, timeout=timeout)

    @staticmethod
    def post(url, headers=None, json=None, timeout=None):
        return _request("POST", url, headers=headers, payload=json,
                        timeout=timeout)

requests = _RequestsShim


from . import media


def oneline(text, limit=None):
    """Collapse ``text`` onto a single line, optionally truncated to ``limit``.

    Multi-line tool output, file contents and model replies are pointless (and
    disruptive) in a one-line status message, so they are flattened: every line
    is stripped, the lines are joined with single spaces, and runs of whitespace
    collapse. When ``limit`` is given the result is truncated with a trailing
    ellipsis if it does not fit.

    This is the single implementation used by the console renderers, the agent
    loop and the sub-agent runner (it previously existed three times, so the
    three call sites could drift apart).
    """
    one = " ".join(line.strip() for line in str(text).splitlines())
    one = " ".join(one.split())
    if limit is not None and len(one) > limit:
        return one[:limit] + "..."
    return one


def plural(count, noun, suffix="s"):
    """``"1 message"`` / ``"4 messages"`` -- for text a human reads.

    Lives here, next to :func:`oneline`, because both the agent loop (compaction
    notes, the good-bye box) and the console (usage lines) build user-facing
    counts; three inline ``'' if n == 1 else 's'`` expressions had already
    drifted before this was factored out.
    """
    return f"{count} {noun}" + ("" if count == 1 else suffix)


def coerce_usage_int(value):
    """Best-effort: coerce a raw usage field to a non-negative int.

    Servers sometimes report ``null``/``None`` or oddly-shaped numbers for token
    usage. This normalises those to 0 so a downstream
    ``accumulate_usage``/``usage["tool_calls"]`` assignment can never raise.
    """
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def usage_int(usage, key):
    """Read one token counter from a usage mapping, defaulting to 0."""
    return coerce_usage_int((usage or {}).get(key))


def list_served_models(server_url, api_key=None, timeout=120):
    """Return the model ids advertised by an OpenAI-compatible server.

    The probe is best-effort and never raises: an unreachable server, a bad
    response or a non-JSON body returns ``None`` so callers can tell "could not
    check" apart from "the server serves no models" (``[]``).
    """
    url = f"{str(server_url).rstrip('/')}/v1/models"

    headers = {
        "Content-Type": "application/json"
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    try:
        response = requests.get(
            url,
            headers=headers,
            timeout=timeout
        )
        response.raise_for_status()
        data = response.json().get("data", [])
        if not isinstance(data, list):
            return None
        return [item.get("id") for item in data
                if isinstance(item, dict) and item.get("id")]

    except requests.exceptions.RequestException:
        # Silent by design: this is a best-effort probe, and the caller already
        # warns the user (see AgentSession._resolve_model). Printing here used to
        # scribble over the session banner.
        return None

    except (json.JSONDecodeError, KeyError, IndexError, TypeError,
            AttributeError):
        return None


def probe_api_key(server_url, api_key, timeout=5):
    """Check whether an API key is accepted by ``{server_url}/v1/models``.

    Returns ``True`` when the server accepts the key (2xx), ``False`` when it
    explicitly rejects it (401/403), and ``None`` when the result is unknown
    (network failure, endpoint missing, server error). Never raises.
    """
    if not api_key:
        return None
    url = f"{str(server_url).rstrip('/')}/v1/models"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    try:
        response = requests.get(url, headers=headers, timeout=timeout)
    except requests.exceptions.RequestException:
        return None
    status = getattr(response, "status_code", None)
    if status in (401, 403):
        return False
    if isinstance(status, int) and 200 <= status < 300:
        return True
    return None


def determine_vllm_model(server_url, api_key=None, timeout=120):
    """In case of a vLLm local server, read the first served model id from
    ``{server_url}/v1/models`` so the caller does not have to name the model.

    Returns the model id, or ``None`` if the server could not be reached or
    did not return a usable response (never raises).
    """
    models = list_served_models(server_url, api_key=api_key, timeout=timeout)
    return models[0] if models else None


def unpack_llm_result(result):
    """Split a :func:`call_openai_server` result into its four fields.

    Returns ``(content, tool_calls, usage, reasoning_content)``. The reasoning
    text needs its own slot (rather than being folded into ``content``) because
    thinking-mode models require it to be passed back verbatim, yet it must
    never be shown to the user as the assistant's reply.

    The shape is fixed: the 4-tuple above, or ``None`` when the call failed
    (which yields four ``None``s). Anything else is a caller error and raises --
    a short 3-tuple used to be accepted silently, which quietly discarded a
    reply's reasoning text instead of surfacing the mismatch.
    """
    if result is None:
        return None, None, None, None
    content, tool_calls, usage, reasoning_content = result
    return content, tool_calls, usage, reasoning_content


#: How many times a *retryable* model request is attempted before giving up.
#: Transport failures and server-side errors (5xx / 429) are usually transient;
#: a 4xx is not (the request itself is wrong), so it is reported immediately.
LLM_MAX_ATTEMPTS = 3
LLM_RETRY_BACKOFF_SECONDS = 1.0
LLM_MAX_RETRY_BACKOFF_SECONDS = 5.0


def _retryable_request_failure(response):
    """Whether a failed request is worth retrying.

    ``response is None`` means the request never produced an HTTP response (a
    timeout, a refused connection, DNS, ...) -- transient by nature. Otherwise
    only rate limiting (429) and server errors (5xx) are retried; any other 4xx
    means the request itself is wrong and repeating it cannot help.
    """
    if response is None:
        return True
    status = getattr(response, "status_code", None)
    return status == 429 or (isinstance(status, int) and status >= 500)


def _parse_completion_payload(body):
    """Parse a non-streaming ``/v1/chat/completions`` JSON body."""
    choice = (body.get("choices") or [{}])[0] or {}
    result = choice.get("message") or {}
    content = result.get("content", "")
    tool_calls = result.get("tool_calls", []) or []
    reasoning_content = result.get("reasoning_content")
    usage = body.get("usage", {}) or {}
    prompt_tokens = coerce_usage_int(usage.get("prompt_tokens", 0))
    completion_tokens = coerce_usage_int(usage.get("completion_tokens", 0))
    total_tokens = coerce_usage_int(
        usage.get("total_tokens",
                  coerce_usage_int(usage.get("prompt_tokens"))
                  + coerce_usage_int(usage.get("completion_tokens"))))
    return content, tool_calls, {
        "finish_reason": choice.get("finish_reason"),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }, reasoning_content


def _abort_handle(handle):
    """Close a response and its socket, unblocking a reader thread."""
    try:
        sock = handle.fp.raw._sock
    except Exception:
        sock = None
    if sock is not None:
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            sock.close()
        except OSError:
            pass
    try:
        handle.close()
    except Exception:
        pass


def _read_with_cancel(handle, read_fn, cancel_check):
    """Yield non-empty reads from ``read_fn`` while polling ``cancel_check``.

    Reads run on a background thread using the connection's real timeout.
    Short ``sock.settimeout`` polls used to be used here, but a timed-out
    socket turns into an unreadable object in Python (``cannot read from
    timed out object``) the next time the stream stalls between SSE chunks.
    Polling a queue instead keeps the stream readable while still allowing a
    cancelled request to abort promptly.
    """
    if cancel_check is None:
        while True:
            item = read_fn()
            if not item:
                return
            yield item
    items = queue.Queue()
    stop = threading.Event()

    def _reader():
        try:
            while not stop.is_set():
                item = read_fn()
                if not item:
                    break
                items.put(("data", item))
        except BaseException as exc:  # noqa: BLE001 -- handed to the consumer
            if not stop.is_set():
                items.put(("error", exc))
        finally:
            items.put(("done", None))

    thread = threading.Thread(
        target=_reader, name="mini-code-llm-stream", daemon=True)
    thread.start()
    try:
        while True:
            if cancel_check():
                raise LLMCancelled()
            try:
                kind, payload = items.get(timeout=0.1)
            except queue.Empty:
                continue
            if kind == "data":
                yield payload
            elif kind == "error":
                if cancel_check():
                    raise LLMCancelled()
                if isinstance(payload, LLMCancelled):
                    raise payload
                raise RequestException(str(payload)) from payload
            else:
                return
    finally:
        stop.set()
        if thread.is_alive():
            _abort_handle(handle)


def _stream_chat_completion(url, headers, payload, timeout, on_delta,
                            cancel_check=None):
    """POST a streaming chat-completion request.

    Returns ``(response, parsed)``.  ``response`` is ``None`` when the request
    produced a usable completion (``parsed`` holds the 4-tuple); otherwise
    ``response`` is a ``_Response`` carrying the HTTP error for the caller's
    normal error/retry handling.

    Handles both SSE (``text/event-stream``) and servers that ignore ``stream``
    and answer with a regular JSON body.  When ``cancel_check`` is given it is
    polled while waiting for stream data so a client can cancel an in-flight
    request promptly without disturbing the socket timeout.
    """
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers=prepared_headers_copy(headers), method="POST")
    try:
        handle = urllib.request.urlopen(
            request, timeout=timeout,
            context=(_ssl_context()
                     if str(url).lower().startswith("https://") else None))
    except urllib.error.HTTPError as error:
        body = error.read() if hasattr(error, "read") else b""
        response = _Response(error.code, body)
        response.url = url
        return response, None
    except (urllib.error.URLError, socket.timeout, TimeoutError, OSError) as error:
        raise RequestException(str(error)) from error

    def _read_lines():
        with closing(_read_with_cancel(
                handle, handle.readline, cancel_check)) as lines:
            for raw_line in lines:
                yield raw_line

    content_type = (handle.headers.get("Content-Type") or "").lower()
    if "application/json" in content_type:
        try:
            chunks = []
            with closing(_read_with_cancel(
                    handle, lambda: handle.read(65536),
                    cancel_check)) as pieces:
                for piece in pieces:
                    chunks.append(piece)
            body = b"".join(chunks)
            response = _Response(getattr(handle, "status", 200), body)
            response.url = url
            if response.status_code >= 400:
                return response, None
            return None, _parse_completion_payload(response.json())
        finally:
            try:
                handle.close()
            except Exception:
                pass

    content_parts = []
    reasoning_parts = []
    saw_reasoning = False
    assembled_calls = {}
    finish_reason = None
    usage = None
    try:
        for raw_line in _read_lines():
            line = raw_line.decode("utf-8", "replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except (ValueError, TypeError) as exc:
                raise RequestException(
                    f"malformed SSE JSON chunk: {oneline(data, 120)}") from exc
            if not isinstance(chunk, dict):
                continue
            if chunk.get("usage"):
                usage = chunk.get("usage")
            choices = chunk.get("choices") or []
            if not choices:
                continue
            choice = choices[0] or {}
            if choice.get("finish_reason"):
                finish_reason = choice.get("finish_reason")
            delta = choice.get("delta")
            if delta is None:
                delta = choice.get("message") or {}
            if not isinstance(delta, dict):
                continue
            text = delta.get("content")
            if text:
                content_parts.append(str(text))
                try:
                    on_delta("content", str(text))
                except Exception:
                    pass
            rtext = delta.get("reasoning_content")
            if rtext is not None:
                saw_reasoning = True
                if rtext:
                    reasoning_parts.append(str(rtext))
                    try:
                        on_delta("reasoning", str(rtext))
                    except Exception:
                        pass
            for tc in delta.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                idx = tc.get("index", 0)
                slot = assembled_calls.setdefault(idx, {
                    "id": "", "type": "function",
                    "function": {"name": "", "arguments": ""},
                })
                if tc.get("id"):
                    slot["id"] = tc.get("id")
                if tc.get("type"):
                    slot["type"] = tc.get("type")
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["function"]["name"] += str(fn.get("name"))
                if fn.get("arguments"):
                    args = fn.get("arguments")
                    slot["function"]["arguments"] += (
                        args if isinstance(args, str) else json.dumps(args))
    finally:
        try:
            handle.close()
        except Exception:
            pass

    usage = usage or {}
    prompt_tokens = coerce_usage_int(usage.get("prompt_tokens", 0))
    completion_tokens = coerce_usage_int(usage.get("completion_tokens", 0))
    total_tokens = coerce_usage_int(
        usage.get("total_tokens",
                  coerce_usage_int(usage.get("prompt_tokens"))
                  + coerce_usage_int(usage.get("completion_tokens"))))
    tool_calls = [assembled_calls[key] for key in sorted(assembled_calls)]
    if not tool_calls:
        tool_calls = []
    content = "".join(content_parts)
    reasoning_content = ("".join(reasoning_parts) if saw_reasoning else None)
    return None, (content, tool_calls, {
        "finish_reason": finish_reason,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }, reasoning_content)


def prepared_headers_copy(headers):
    return dict(headers or {})


#: Transcript-only keys kept for the CLI/UI (and clients reading the exported
#: transcript); they must never reach an OpenAI-compatible endpoint.
UI_ONLY_MESSAGE_KEYS = ("created_at",)


def _request_messages(messages):
    """Drop transcript-only keys before a message is sent to the model."""
    cleaned = []
    for message in messages:
        if isinstance(message, dict) and any(
                key in message for key in UI_ONLY_MESSAGE_KEYS):
            cleaned.append({key: value for key, value in message.items()
                            if key not in UI_ONLY_MESSAGE_KEYS})
        else:
            cleaned.append(message)
    return cleaned


def call_openai_server(messages, max_tokens=2048, temperature=0.0, model="default",
                       server_url=None, api_key=None, tools=None, timeout=300,
                       console=None, stream_callback=None, cancel_check=None):
    """Query an OpenAI-compatible server (local or remote) using ``requests``.

    Supports authentication via API key if provided.

    ``timeout`` is the number of seconds before the HTTP request is aborted.
    Reasoning models can take a while to produce a response, so the default is
    deliberately high.

    ``console`` is the renderer that receives failure notes. The agent loop
    passes the session's console so a sub-agent's errors stay on its own screen
    (or redirected stream); when omitted, the module-level console is used.

    Returns ``(content, tool_calls, usage, reasoning_content)``. On any failure
    it prints a diagnostic and returns ``(None, None, None, None)`` so the
    caller can degrade gracefully instead of crashing; use
    :func:`unpack_llm_result` to unpack that 4-tuple.

    ``reasoning_content`` is the chain-of-thought text that thinking-mode
    servers (DeepSeek V3.2+ ``deepseek-reasoner``, ...) return alongside
    ``content``. It is returned separately -- never merged into ``content`` --
    because it must be preserved verbatim and sent back on the *assistant*
    message: for requests that carry ``tools``, the API rejects the follow-up
    request with HTTP 400 ("The `reasoning_content` in the thinking mode must
    be passed back to the API") if any earlier assistant turn dropped it. It is
    also not user-visible output, so the console never renders it.
    """
    url = f"{server_url}/v1/chat/completions"

    headers = {
        "Content-Type": "application/json"
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    # Note: the request timeout is a *transport* concern and is passed to
    # ``requests.post(timeout=...)`` below, not put in the JSON body -- it is
    # not a field of the chat-completions API, and strict gateways reject
    # unexpected keys.
    payload = {
        "model": model,
        "messages": media.materialize_messages(_request_messages(messages)),
        "temperature": temperature,
    }

    if max_tokens is not None:
        payload["max_tokens"] = max_tokens

    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"

    # A transient network/5xx failure should not silently end a turn (and, in a
    # benchmark, a whole trial). Retry a bounded number of times with a short
    # exponential backoff; a non-retryable failure is reported immediately.
    last_error = None
    last_response = None
    stream_emitted = False

    def tracked_stream_callback(kind, text):
        nonlocal stream_emitted
        stream_emitted = True
        stream_callback(kind, text)

    for attempt in range(1, LLM_MAX_ATTEMPTS + 1):
        # Bound up front so that a failure *during* the request itself (a
        # timeout, a refused connection, DNS failure, ...) does not leave
        # ``response`` unassigned -- otherwise the error handler below crashes
        # with "local variable 'response' where it is not associated with a
        # value".
        response = None
        try:
            if stream_callback is not None:
                stream_payload = dict(payload)
                stream_payload["stream"] = True
                stream_payload["stream_options"] = {"include_usage": True}
                response, parsed = _stream_chat_completion(
                    url, headers, stream_payload, timeout,
                    tracked_stream_callback, cancel_check=cancel_check)
                if response is None:
                    return parsed
                if response.status_code in (400, 422):
                    # Some servers do not understand ``stream_options``; retry a
                    # plain streamed request before giving up on streaming.
                    response, parsed = _stream_chat_completion(
                        url, headers, dict(payload, stream=True), timeout,
                        tracked_stream_callback, cancel_check=cancel_check)
                    if response is None:
                        return parsed
                if response.status_code != 429 and 400 <= response.status_code < 500:
                    # Streaming rejected outright: fall back to a regular request.
                    response = None
            if response is None:
                response = requests.post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=timeout
                )
            response.raise_for_status()

            # Parse the body once: a second ``response.json()`` call re-decodes it
            # and can raise on a server that sends a slightly different body.
            body = response.json()
            return _parse_completion_payload(body)

        except LLMCancelled:
            raise
        except requests.exceptions.RequestException as e:
            last_error, last_response = e, response
            if stream_emitted:
                # Partial output already reached the UI; retrying would
                # duplicate deltas in the transcript.
                break
            if attempt < LLM_MAX_ATTEMPTS and _retryable_request_failure(response):
                delay = min(LLM_RETRY_BACKOFF_SECONDS * (2 ** (attempt - 1)),
                            LLM_MAX_RETRY_BACKOFF_SECONDS)
                time.sleep(delay)
                continue
            break
        except (json.JSONDecodeError, KeyError, IndexError) as e:
            _report(f"Error processing the model's response: {e}",
                    console=console)
            return None, None, None, None
        except Exception as e:  # noqa: BLE001 -- a network/parse hiccup must not crash the loop
            _report(f"Unexpected error calling the model server: {e}",
                    console=console)
            return None, None, None, None

    if last_error is not None:
        _report_request_failure(last_error, last_response, console=console)
    return None, None, None, None


def _report(message, level="error", console=None):
    """Report a request failure through the console, never straight to stderr.

    ``console`` defaults to the module-level renderer for callers that have no
    session (and for backward compatibility). The agent loop passes its own so
    sub-agent failures do not leak onto the user's terminal.

    ``ui`` imports :func:`oneline` from this module, so the console is imported
    lazily here to keep the import graph acyclic. A single note -- rather than a
    multi-line ``print`` -- keeps the transient region intact: this can fire
    while the "… thinking" spinner owns the bottom line, and writing multi-line
    text underneath it left the screen mangled.
    """
    if console is None:
        from . import ui  # local: ui imports oneline from here
        console = ui.console
    console.note(oneline(message, 300), level)


def _report_request_failure(error, response, console=None):
    """Explain an HTTP failure, folding the server's own words into one line.

    Only the response is inspected more closely when there *is* one: a
    request-level failure (timeout, refused connection, DNS) leaves ``response``
    as None, and there is nothing to inspect then. The body is the useful part
    (servers put the real reason there), so it is kept -- collapsed and
    truncated -- instead of dumping the whole payload into the terminal.
    """
    if response is None:
        _report(f"HTTP error talking to the model server: {error}",
                console=console)
        return
    status = getattr(response, "status_code", "?")
    detail = ""
    try:
        body = response.text or ""
        try:
            body = json.dumps(response.json())
        except json.JSONDecodeError:
            pass  # not JSON: the raw body is the best we have
        if body.strip():
            detail = f": {oneline(body, 200)}"
    except Exception as e:  # a broken response must not break the report
        detail = f" (and the error body was unreadable: {e})"
    _report(f"HTTP {status} from the model server: {error}{detail}",
            console=console)
