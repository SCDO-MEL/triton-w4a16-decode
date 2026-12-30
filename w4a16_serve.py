"""Zero-extra-dependency OpenAI-compatible local streaming server for w4a16-triton.

Wraps CUDAGraphDecoder (W4A16 + StaticCache / Int8StaticCache + CUDA Graph) in a
pure-stdlib ThreadingHTTPServer exposing:
  GET  /health
  GET  /v1/models
  POST /v1/chat/completions   (stream: false JSON & stream: true OpenAI SSE)

Example:
  w4a16-serve --model Qwen/Qwen2.5-0.5B-Instruct --group-size 128 --kv-cache-dtype int8
"""
from __future__ import annotations

import os

# Must be set before importing torch so Triton kernels can be captured into CUDA graphs.
os.environ.setdefault("PYTORCH_ALLOC_CONF", "backend:native")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "backend:native")

import argparse
from collections.abc import Iterator
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import sys
import threading
import time
import uuid

SSE_DONE = "data: [DONE]\n\n"


def _extract_message_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts)
    if content is None:
        return ""
    return str(content)


def format_chat_prompt(messages: list[dict], tokenizer=None) -> str:
    """Format OpenAI-style chat messages using tokenizer.apply_chat_template when available."""
    normalized = [
        {"role": str(m["role"]), "content": _extract_message_text(m.get("content", ""))}
        for m in messages
    ]
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        if getattr(tokenizer, "chat_template", None):
            return tokenizer.apply_chat_template(
                normalized, tokenize=False, add_generation_prompt=True
            )
    lines = [f"{m['role']}: {m['content']}" for m in normalized]
    lines.append("assistant: ")
    return "\n".join(lines)


def parse_chat_completion_request(payload: dict, default_model: str) -> dict:
    """Validate and normalize a POST /v1/chat/completions JSON body."""
    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object")
    messages = payload.get("messages")
    if not isinstance(messages, list) or len(messages) == 0:
        raise ValueError("'messages' must be a non-empty list of chat message objects")
    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict) or "role" not in msg or "content" not in msg:
            raise ValueError(f"messages[{idx}] must be an object with 'role' and 'content'")

    model = str(payload.get("model") or default_model)

    raw_max_tokens = payload.get("max_tokens", payload.get("max_completion_tokens", 256))
    try:
        max_tokens = int(raw_max_tokens)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"'max_tokens' must be a positive integer, got {raw_max_tokens!r}") from exc
    if max_tokens <= 0:
        raise ValueError(f"'max_tokens' must be positive, got {max_tokens}")

    try:
        temperature = float(payload.get("temperature", 0.7))
    except (TypeError, ValueError) as exc:
        raise ValueError("'temperature' must be a number") from exc
    if temperature < 0.0:
        raise ValueError(f"'temperature' must be >= 0, got {temperature}")

    try:
        top_p = float(payload.get("top_p", 1.0))
    except (TypeError, ValueError) as exc:
        raise ValueError("'top_p' must be a number") from exc
    if not (0.0 < top_p <= 1.0):
        raise ValueError(f"'top_p' must be in (0, 1], got {top_p}")

    try:
        top_k = int(payload.get("top_k", 0))
    except (TypeError, ValueError) as exc:
        raise ValueError("'top_k' must be an integer") from exc
    if top_k < 0:
        raise ValueError(f"'top_k' must be >= 0, got {top_k}")

    stream = bool(payload.get("stream", False))

    seed = payload.get("seed", None)
    if seed is not None:
        try:
            seed = int(seed)
        except (TypeError, ValueError) as exc:
            raise ValueError("'seed' must be an integer or null") from exc

    return {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "stream": stream,
        "seed": seed,
    }


def build_completion_response(
    *,
    completion_id: str,
    created: int,
    model: str,
    content: str,
    finish_reason: str,
    prompt_tokens: int,
    completion_tokens: int,
    ttft_ms: float | None = None,
    total_ms: float | None = None,
    tok_per_s: float | None = None,
) -> dict:
    """Build a standard OpenAI chat.completion JSON response dict."""
    resp = {
        "id": completion_id,
        "object": "chat.completion",
        "created": int(created),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": int(prompt_tokens),
            "completion_tokens": int(completion_tokens),
            "total_tokens": int(prompt_tokens) + int(completion_tokens),
        },
    }
    if ttft_ms is not None or total_ms is not None or tok_per_s is not None:
        resp["timings"] = {
            "ttft_ms": round(float(ttft_ms), 2) if ttft_ms is not None else None,
            "total_ms": round(float(total_ms), 2) if total_ms is not None else None,
            "tok_per_s": round(float(tok_per_s), 2) if tok_per_s is not None else None,
        }
    return resp


def format_sse_chunk(
    *,
    completion_id: str,
    created: int,
    model: str,
    delta: dict,
    finish_reason: str | None = None,
    usage: dict | None = None,
) -> str:
    """Format one OpenAI chat.completion.chunk SSE frame."""
    chunk = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": int(created),
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }
        ],
    }
    if usage is not None:
        chunk["usage"] = usage
    return f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"


class W4A16ServerEngine:
    """Thread-safe inference engine wrapping a CUDAGraphDecoder + tokenizer."""

    def __init__(
        self,
        *,
        decoder,
        tokenizer,
        model_name: str,
        group_size: int | None = 128,
        eos_token_ids: tuple[int, ...] | None = None,
    ):
        self.decoder = decoder
        self.tokenizer = tokenizer
        self.model_name = model_name
        self.group_size = group_size
        self.created = int(time.time())
        self._lock = threading.Lock()

        if eos_token_ids is None:
            raw_eos = getattr(tokenizer, "eos_token_id", None)
            if raw_eos is None:
                self.eos_token_ids: tuple[int, ...] = ()
            elif isinstance(raw_eos, int):
                self.eos_token_ids = (raw_eos,)
            else:
                self.eos_token_ids = tuple(int(x) for x in raw_eos)
        else:
            self.eos_token_ids = tuple(int(x) for x in eos_token_ids)

    @classmethod
    def from_pretrained(
        cls,
        model_name: str,
        *,
        group_size: int = 128,
        max_cache_len: int = 2048,
        kv_cache_dtype: str = "fp16",
        kv_quant_mode: str = "asymmetric",
        kv_group_size: int | None = None,
        dtype: str = "fp16",
        checkpoint: str | None = None,
        device: str = "cuda",
    ) -> "W4A16ServerEngine":
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import w4a16_triton as w4

        torch_dtype = torch.bfloat16 if dtype == "bf16" else torch.float16
        tokenizer = AutoTokenizer.from_pretrained(model_name)

        if checkpoint:
            model = w4.build_model_skeleton(model_name, dtype=torch_dtype)
            model = w4.load_w4a16_checkpoint(model, checkpoint, device=device)
            effective_group_size = group_size
        else:
            try:
                model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch_dtype)
            except TypeError:
                model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch_dtype)
            model = model.to(device).eval()
            if group_size and group_size > 0:
                model, _ = w4.quantize_model_w4a16(model, group_size=group_size)
                effective_group_size = int(group_size)
            else:
                effective_group_size = 0

        decoder = w4.CUDAGraphDecoder(
            model,
            batch_size=1,
            max_cache_len=max_cache_len,
            device=device,
            kv_cache_dtype=kv_cache_dtype,
            kv_quant_mode=kv_quant_mode,
            kv_group_size=kv_group_size,
        )
        # Collect EOS ids from both tokenizer and model generation_config if present.
        eos_set: list[int] = []
        for candidate in (
            getattr(tokenizer, "eos_token_id", None),
            getattr(getattr(model, "generation_config", None), "eos_token_id", None),
            getattr(getattr(model, "config", None), "eos_token_id", None),
        ):
            if candidate is None:
                continue
            if isinstance(candidate, int):
                if candidate not in eos_set:
                    eos_set.append(candidate)
            elif isinstance(candidate, (list, tuple)):
                for cid in candidate:
                    if int(cid) not in eos_set:
                        eos_set.append(int(cid))

        return cls(
            decoder=decoder,
            tokenizer=tokenizer,
            model_name=model_name,
            group_size=effective_group_size,
            eos_token_ids=tuple(eos_set),
        )

    def health_info(self) -> dict:
        return {
            "status": "ok",
            "model": self.model_name,
            "kv_cache_dtype": getattr(self.decoder, "kv_cache_dtype", "fp16"),
            "kv_quant_mode": getattr(self.decoder, "kv_quant_mode", "asymmetric"),
            "kv_group_size": getattr(self.decoder, "kv_group_size", None),
            "group_size": self.group_size,
            "max_cache_len": getattr(self.decoder, "max_cache_len", 0),
        }

    def models_info(self) -> dict:
        return {
            "object": "list",
            "data": [
                {
                    "id": self.model_name,
                    "object": "model",
                    "created": self.created,
                    "owned_by": "w4a16-triton",
                }
            ],
        }

    def stream_chat(self, req: dict) -> Iterator[dict]:
        """Yield incremental text deltas and a final summary event."""
        import torch

        prompt = format_chat_prompt(req["messages"], self.tokenizer)
        encoded = self.tokenizer(prompt, return_tensors="pt")
        input_ids = encoded["input_ids"]
        prompt_tokens = int(input_ids.shape[1])

        max_cache_len = int(self.decoder.max_cache_len)
        if prompt_tokens >= max_cache_len:
            raise ValueError(
                f"Prompt length ({prompt_tokens}) must be < max_cache_len ({max_cache_len})"
            )
        max_new = min(int(req["max_tokens"]), max_cache_len - prompt_tokens)
        do_sample = float(req["temperature"]) > 0.0

        eos_set = set(self.eos_token_ids)
        generated_ids: list[int] = []
        emitted_text = ""
        finish_reason = "length"

        with self._lock:
            generator = None
            if req.get("seed") is not None:
                dev = getattr(self.decoder, "device", torch.device("cpu"))
                generator = torch.Generator(device=dev).manual_seed(int(req["seed"]))

            t_start = time.perf_counter()
            ttft_ms: float | None = None

            for tok_tensor in self.decoder.stream_generate(
                input_ids,
                max_new_tokens=max_new,
                do_sample=do_sample,
                temperature=float(req["temperature"]),
                top_k=int(req["top_k"]),
                top_p=float(req["top_p"]),
                eos_token_id=self.eos_token_ids or None,
                generator=generator,
            ):
                tok_id = int(tok_tensor[0, 0].item())
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t_start) * 1000.0

                if tok_id in eos_set:
                    finish_reason = "stop"
                    break

                generated_ids.append(tok_id)
                decoded = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
                # Hold back incomplete trailing UTF-8 replacement characters until completed.
                if decoded.endswith("\ufffd"):
                    continue
                if len(decoded) > len(emitted_text):
                    delta = decoded[len(emitted_text):]
                    emitted_text = decoded
                    yield {"type": "delta", "text": delta}

            # Flush any remaining text if loop ended while holding back a partial char.
            if generated_ids:
                final_decoded = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
                if len(final_decoded) > len(emitted_text):
                    yield {"type": "delta", "text": final_decoded[len(emitted_text):]}

            total_s = time.perf_counter() - t_start
            total_ms = total_s * 1000.0
            n_comp = len(generated_ids)
            tok_per_s = (n_comp / total_s) if total_s > 0 else 0.0

        yield {
            "type": "done",
            "finish_reason": finish_reason,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": n_comp,
            "ttft_ms": ttft_ms if ttft_ms is not None else total_ms,
            "total_ms": total_ms,
            "tok_per_s": tok_per_s,
        }

    def close(self) -> None:
        if hasattr(self.decoder, "close"):
            self.decoder.close()


class _ReuseThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def create_server(
    engine: W4A16ServerEngine,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    quiet: bool = False,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer serving OpenAI-compatible endpoints."""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            if not quiet:
                super().log_message(format, *args)

        def _send_json(self, status: int, body: dict) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def _send_error_json(self, status: int, message: str, err_type: str = "invalid_request_error") -> None:
            self._send_json(status, {"error": {"message": message, "type": err_type}})

        def do_OPTIONS(self) -> None:  # noqa: N802
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close")
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path == "/health":
                self._send_json(HTTPStatus.OK, engine.health_info())
                return
            if path == "/v1/models":
                self._send_json(HTTPStatus.OK, engine.models_info())
                return
            self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown endpoint: {path}", "not_found")

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path != "/v1/chat/completions":
                self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown endpoint: {path}", "not_found")
                return

            try:
                content_length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_error_json(HTTPStatus.BAD_REQUEST, "Invalid Content-Length header")
                return

            raw_body = self.rfile.read(content_length) if content_length > 0 else b""
            try:
                payload = json.loads(raw_body.decode("utf-8"))
            except Exception as exc:
                self._send_error_json(HTTPStatus.BAD_REQUEST, f"Invalid JSON body: {exc}")
                return

            try:
                req = parse_chat_completion_request(payload, default_model=engine.model_name)
            except ValueError as exc:
                self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
                return

            completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
            created = int(time.time())
            model_id = req["model"]

            if not req["stream"]:
                parts: list[str] = []
                done_ev: dict = {}
                try:
                    for ev in engine.stream_chat(req):
                        if ev["type"] == "delta":
                            parts.append(ev["text"])
                        elif ev["type"] == "done":
                            done_ev = ev
                except ValueError as exc:
                    self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
                    return
                except Exception as exc:
                    self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc), "server_error")
                    return

                resp = build_completion_response(
                    completion_id=completion_id,
                    created=created,
                    model=model_id,
                    content="".join(parts),
                    finish_reason=done_ev.get("finish_reason", "stop"),
                    prompt_tokens=done_ev.get("prompt_tokens", 0),
                    completion_tokens=done_ev.get("completion_tokens", 0),
                    ttft_ms=done_ev.get("ttft_ms"),
                    total_ms=done_ev.get("total_ms"),
                    tok_per_s=done_ev.get("tok_per_s"),
                )
                self._send_json(HTTPStatus.OK, resp)
                return

            # Streaming SSE response
            try:
                event_iter = engine.stream_chat(req)
                first_ev = next(event_iter)
            except ValueError as exc:
                self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
                return
            except Exception as exc:
                self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc), "server_error")
                return

            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Connection", "close")
            self.end_headers()

            def _write_sse(frame: str) -> None:
                self.wfile.write(frame.encode("utf-8"))
                self.wfile.flush()

            try:
                _write_sse(
                    format_sse_chunk(
                        completion_id=completion_id,
                        created=created,
                        model=model_id,
                        delta={"role": "assistant", "content": ""},
                    )
                )

                def _handle_event(ev: dict) -> None:
                    if ev["type"] == "delta" and ev["text"]:
                        _write_sse(
                            format_sse_chunk(
                                completion_id=completion_id,
                                created=created,
                                model=model_id,
                                delta={"content": ev["text"]},
                            )
                        )
                    elif ev["type"] == "done":
                        usage = {
                            "prompt_tokens": int(ev.get("prompt_tokens", 0)),
                            "completion_tokens": int(ev.get("completion_tokens", 0)),
                            "total_tokens": int(ev.get("prompt_tokens", 0)) + int(ev.get("completion_tokens", 0)),
                        }
                        _write_sse(
                            format_sse_chunk(
                                completion_id=completion_id,
                                created=created,
                                model=model_id,
                                delta={},
                                finish_reason=ev.get("finish_reason", "stop"),
                                usage=usage,
                            )
                        )

                _handle_event(first_ev)
                for ev in event_iter:
                    _handle_event(ev)
                _write_sse(SSE_DONE)
            except BrokenPipeError:
                pass

    return _ReuseThreadingHTTPServer((host, int(port)), Handler)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="w4a16-serve",
        description="Zero-dependency OpenAI-compatible local streaming server for w4a16-triton.",
    )
    p.add_argument("--model", required=True, help="Hugging Face model ID or local path")
    p.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    p.add_argument("--group-size", type=int, default=128, help="W4A16 weight group size (0 = FP16)")
    p.add_argument("--max-cache-len", type=int, default=2048, help="Static KV cache length")
    p.add_argument(
        "--kv-cache-dtype",
        choices=["fp16", "int8"],
        default="fp16",
        help="KV cache dtype (default: fp16)",
    )
    p.add_argument(
        "--kv-quant-mode",
        choices=["asymmetric", "symmetric"],
        default="asymmetric",
        help="INT8 KV quantization mode (default: asymmetric)",
    )
    p.add_argument(
        "--kv-group-size",
        type=int,
        default=None,
        help="Optional head-dim group size for INT8 KV cache (e.g. 32)",
    )
    p.add_argument("--dtype", choices=["fp16", "bf16"], default="fp16", help="Compute dtype")
    p.add_argument("--checkpoint", default=None, help="Optional saved W4A16 checkpoint directory")
    p.add_argument("--device", default="cuda", help="Target device (default: cuda)")
    p.add_argument("--quiet", action="store_true", help="Suppress per-request access logs")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    print(
        f"[w4a16-serve] loading {args.model} (group_size={args.group_size}, "
        f"kv={args.kv_cache_dtype}/{args.kv_quant_mode}"
        f"{f' g={args.kv_group_size}' if args.kv_group_size else ''}, "
        f"max_cache_len={args.max_cache_len})...",
        flush=True,
    )
    engine = W4A16ServerEngine.from_pretrained(
        args.model,
        group_size=args.group_size,
        max_cache_len=args.max_cache_len,
        kv_cache_dtype=args.kv_cache_dtype,
        kv_quant_mode=args.kv_quant_mode,
        kv_group_size=args.kv_group_size,
        dtype=args.dtype,
        checkpoint=args.checkpoint,
        device=args.device,
    )
    server = create_server(engine, host=args.host, port=args.port, quiet=args.quiet)
    actual_host, actual_port = server.server_address[:2]
    print(
        f"[w4a16-serve] ready on http://{actual_host}:{actual_port} "
        f"(capture={getattr(engine.decoder, 'capture_s', 0.0):.2f}s)",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
