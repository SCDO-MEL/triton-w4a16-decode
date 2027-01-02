"""Zero-extra-dependency OpenAI-compatible local streaming server for w4a16-triton.

Wraps CUDAGraphDecoder (W4A16 + StaticCache / Int8StaticCache / Int4StaticCache + CUDA Graph) in a
pure-stdlib ThreadingHTTPServer exposing:
  GET  /health
  GET  /v1/models
  POST /v1/chat/completions   (stream: false JSON & stream: true OpenAI SSE)
  POST /v1/completions        (stream: false JSON & stream: true OpenAI SSE)

v0.8.0: multi-turn prefix KV-cache reuse (enabled by default, disable with
--no-prefix-cache) reported as usage.prompt_tokens_details.cached_tokens, and
OpenAI-style "stop" sequences for streaming and non-streaming responses.

Example:
  w4a16-serve --model Qwen/Qwen2.5-0.5B-Instruct --group-size 128 --kv-cache-dtype int8
"""
from __future__ import annotations

import os

# Must be set before importing torch so Triton kernels can be captured into CUDA graphs.
os.environ.setdefault("PYTORCH_ALLOC_CONF", "backend:native")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "backend:native")

import argparse
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from concurrent.futures import ThreadPoolExecutor
import hmac
import inspect
import json
import queue
import re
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


def _normalize_tools(tools) -> list[dict]:
    """Validate OpenAI-style tools and return them as [{"type": "function", "function": {...}}]."""
    if tools is None:
        return []
    if not isinstance(tools, list):
        raise ValueError("'tools' must be a list of tool definitions")
    out = []
    for idx, tool in enumerate(tools):
        if not isinstance(tool, dict):
            raise ValueError(f"tools[{idx}] must be an object")
        fn = tool.get("function", tool)
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn.get("name"):
            raise ValueError(f"tools[{idx}] must define a function with a non-empty 'name'")
        if tool.get("type", "function") != "function":
            raise ValueError(f"tools[{idx}].type must be 'function'")
        out.append({"type": "function", "function": dict(fn)})
    return out


def normalize_tool_choice(tool_choice, tools: list[dict]):
    """Return 'auto', 'none', 'required', or a function name for a named tool_choice."""
    if tool_choice is None:
        return "auto"
    if isinstance(tool_choice, str):
        if tool_choice not in ("auto", "none", "required"):
            raise ValueError("'tool_choice' must be 'auto', 'none', 'required', or a named function object")
        return tool_choice
    if isinstance(tool_choice, dict):
        fn = tool_choice.get("function")
        name = fn.get("name") if isinstance(fn, dict) else None
        if tool_choice.get("type", "function") != "function" or not isinstance(name, str) or not name:
            raise ValueError("'tool_choice' object must be {'type': 'function', 'function': {'name': ...}}")
        if tools and name not in {t["function"]["name"] for t in tools}:
            raise ValueError(f"'tool_choice' names unknown function {name!r}")
        return name
    raise ValueError("'tool_choice' must be a string or an object")


def normalize_response_format(response_format) -> str:
    """Return 'text', 'json_object', or 'json_schema' for an OpenAI-style response_format."""
    if response_format is None:
        return "text"
    if isinstance(response_format, str):
        typ = response_format
    elif isinstance(response_format, dict):
        typ = response_format.get("type", "text")
    else:
        raise ValueError("'response_format' must be an object like {'type': 'json_object'}")
    if typ not in ("text", "json_object", "json_schema"):
        raise ValueError(
            f"'response_format.type' must be 'text', 'json_object', or 'json_schema', got {typ!r}"
        )
    if typ == "json_schema":
        if not isinstance(response_format, dict) or not isinstance(response_format.get("json_schema"), dict):
            raise ValueError("'response_format.json_schema' must be an object with 'name' and 'schema'")
        js = response_format["json_schema"]
        if not isinstance(js.get("schema"), dict):
            raise ValueError("'response_format.json_schema.schema' must be a JSON Schema object")
    return typ


def extract_response_format_schema(response_format) -> dict | None:
    """Extract normalized {'name', 'schema', 'strict'} when response_format is json_schema."""
    if not isinstance(response_format, dict) or response_format.get("type") != "json_schema":
        return None
    js = response_format.get("json_schema")
    if not isinstance(js, dict) or not isinstance(js.get("schema"), dict):
        raise ValueError("'response_format.json_schema.schema' must be a JSON Schema object")
    name = str(js.get("name") or "response")
    strict = bool(js.get("strict", False))
    return {"name": name, "schema": js["schema"], "strict": strict}


def _json_type_matches(value, expected_type: str) -> bool:
    if expected_type == "object":
        return isinstance(value, dict)
    if expected_type == "array":
        return isinstance(value, list)
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "null":
        return value is None
    return True


def validate_json_schema(data, schema: dict, path: str = "$") -> list[str]:
    """Pure-Python JSON Schema validator supporting common OpenAI Structured Output keywords.

    Returns a list of error strings (empty list means valid).
    """
    if not isinstance(schema, dict):
        return []
    errors: list[str] = []

    if "const" in schema and data != schema["const"]:
        errors.append(f"{path}: expected constant {schema['const']!r}, got {data!r}")
        return errors

    if "enum" in schema:
        if data not in schema["enum"]:
            errors.append(f"{path}: value {data!r} not in enum {schema['enum']!r}")
            return errors

    if "type" in schema:
        expected = schema["type"]
        allowed = [expected] if isinstance(expected, str) else list(expected)
        if not any(_json_type_matches(data, t) for t in allowed):
            errors.append(f"{path}: expected type {expected!r}, got {type(data).__name__}")
            return errors

    if isinstance(data, dict):
        req_keys = schema.get("required") or []
        for k in req_keys:
            if k not in data:
                errors.append(f"{path}: missing required key {k!r}")
        props = schema.get("properties") or {}
        for k, sub_schema in props.items():
            if k in data and isinstance(sub_schema, dict):
                errors.extend(validate_json_schema(data[k], sub_schema, f"{path}.{k}"))
        add_props = schema.get("additionalProperties", True)
        if add_props is False:
            for k in data:
                if k not in props:
                    errors.append(f"{path}: unexpected additional property {k!r}")
        elif isinstance(add_props, dict):
            for k, v in data.items():
                if k not in props:
                    errors.extend(validate_json_schema(v, add_props, f"{path}.{k}"))
    elif isinstance(data, list):
        if "minItems" in schema and len(data) < int(schema["minItems"]):
            errors.append(f"{path}: array length {len(data)} < minItems {schema['minItems']}")
        if "maxItems" in schema and len(data) > int(schema["maxItems"]):
            errors.append(f"{path}: array length {len(data)} > maxItems {schema['maxItems']}")
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for idx, elem in enumerate(data):
                errors.extend(validate_json_schema(elem, item_schema, f"{path}[{idx}]"))
    elif isinstance(data, str):
        if "minLength" in schema and len(data) < int(schema["minLength"]):
            errors.append(f"{path}: string length {len(data)} < minLength {schema['minLength']}")
        if "maxLength" in schema and len(data) > int(schema["maxLength"]):
            errors.append(f"{path}: string length {len(data)} > maxLength {schema['maxLength']}")
    elif isinstance(data, (int, float)) and not isinstance(data, bool):
        if "minimum" in schema and data < schema["minimum"]:
            errors.append(f"{path}: value {data} < minimum {schema['minimum']}")
        if "maximum" in schema and data > schema["maximum"]:
            errors.append(f"{path}: value {data} > maximum {schema['maximum']}")

    return errors


def _has_balanced_json_object(text: str) -> bool:
    """Return True once text contains a complete balanced top-level JSON object."""
    start = text.find("{")
    if start < 0:
        return False
    depth = 0
    in_str = False
    escape = False
    for ch in text[start:]:
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return True
    return False


def _prepare_template_messages(messages: list[dict]) -> list[dict]:
    """Normalize messages for apply_chat_template, keeping assistant tool_calls and tool results."""
    out = []
    for m in messages:
        role = str(m["role"])
        item = {"role": role, "content": _extract_message_text(m.get("content", ""))}
        if role == "assistant" and m.get("tool_calls"):
            calls = []
            for tc in m["tool_calls"]:
                fn = tc.get("function", {}) if isinstance(tc, dict) else {}
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args) if args.strip() else {}
                    except ValueError:
                        pass
                calls.append({"type": "function", "function": {"name": fn.get("name", ""), "arguments": args}})
            item["tool_calls"] = calls
        if role == "tool" and m.get("name"):
            item["name"] = str(m["name"])
        out.append(item)
    return out


def _tools_fallback_text(tools: list[dict], tool_choice) -> str:
    lines = [
        "# Tools",
        "",
        "You may call one or more functions to assist with the user query.",
        "",
        "You are provided with function signatures within <tools></tools> XML tags:",
        "<tools>",
    ]
    lines += [json.dumps(t, ensure_ascii=False) for t in tools]
    lines += [
        "</tools>",
        "",
        "For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:",
        "<tool_call>",
        '{"name": <function-name>, "arguments": <args-json-object>}',
        "</tool_call>",
    ]
    if isinstance(tool_choice, str) and tool_choice not in ("auto", "none", "required"):
        lines.append(f"You must call the function {tool_choice}.")
    elif tool_choice == "required":
        lines.append("You must call one of the functions.")
    return "\n".join(lines)


JSON_OBJECT_INSTRUCTION = (
    "Respond with a single valid JSON object and nothing else. "
    "Do not include explanations or markdown code fences."
)


def _inject_system_text(messages: list[dict], text: str) -> list[dict]:
    msgs = [dict(m) for m in messages]
    if msgs and msgs[0]["role"] == "system":
        msgs[0]["content"] = (msgs[0]["content"] + "\n\n" + text) if msgs[0]["content"] else text
    else:
        msgs.insert(0, {"role": "system", "content": text})
    return msgs


def format_chat_prompt(
    messages: list[dict],
    tokenizer=None,
    tools: list[dict] | None = None,
    tool_choice="auto",
    response_format: str = "text",
    json_schema: dict | None = None,
) -> str:
    """Format OpenAI-style chat messages using tokenizer.apply_chat_template when available.

    tools are passed to apply_chat_template(..., tools=tools) when the tokenizer supports it;
    otherwise the Qwen2.5/Hermes-style tool instructions are injected into the system prompt.
    """
    normalized = _prepare_template_messages(messages)
    use_tools = bool(tools) and tool_choice != "none"
    if response_format == "json_object":
        normalized = _inject_system_text(normalized, JSON_OBJECT_INSTRUCTION)
    elif response_format == "json_schema" and isinstance(json_schema, dict):
        schema_name = str(json_schema.get("name") or "response")
        schema_json = json.dumps(json_schema.get("schema", {}), separators=(",", ":"), ensure_ascii=False)
        instruction = (
            f"Respond with a single valid JSON object strictly conforming to JSON Schema '{schema_name}' "
            f"and nothing else. Do not include explanations or markdown code fences.\n"
            f"Schema: {schema_json}"
        )
        normalized = _inject_system_text(normalized, instruction)
    if isinstance(tool_choice, str) and tool_choice not in ("auto", "none", "required") and use_tools:
        normalized = _inject_system_text(normalized, f"You must call the function {tool_choice}.")
    elif tool_choice == "required" and use_tools:
        normalized = _inject_system_text(normalized, "You must call one of the available functions.")

    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        if getattr(tokenizer, "chat_template", None):
            if use_tools:
                try:
                    return tokenizer.apply_chat_template(
                        normalized, tools=tools, tokenize=False, add_generation_prompt=True
                    )
                except (TypeError, ValueError, KeyError):
                    pass
            plain = [{"role": m["role"], "content": m["content"]} for m in normalized]
            rendered = tokenizer.apply_chat_template(plain, tokenize=False, add_generation_prompt=True)
            if use_tools:
                rendered = _tools_fallback_text(tools, tool_choice) + "\n" + rendered
            return rendered
    if use_tools:
        normalized = _inject_system_text(normalized, _tools_fallback_text(tools, tool_choice))
    lines = [f"{m['role']}: {m['content']}" for m in normalized]
    lines.append("assistant: ")
    return "\n".join(lines)


_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_TOOL_CALL_OPEN = "<tool_call>"


def _coerce_tool_call(obj) -> dict | None:
    if not isinstance(obj, dict):
        return None
    if "name" not in obj and isinstance(obj.get("function"), dict):
        obj = obj["function"]
    name = obj.get("name")
    if not isinstance(name, str) or not name:
        return None
    args = obj.get("arguments", obj.get("parameters", {}))
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except ValueError:
            return None
    if args is None:
        args = {}
    if not isinstance(args, dict):
        return None
    return {
        "id": "call_" + uuid.uuid4().hex[:24],
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
    }


def parse_tool_calls(text: str) -> tuple[list[dict], str | None]:
    """Parse Qwen2.5/Hermes-style <tool_call>{...}</tool_call> blocks into OpenAI tool_calls.

    Returns (tool_calls, content). content is the text outside the tool-call blocks (or None if
    empty). If no block parses into a valid call, returns ([], original text) so malformed output
    is returned to the client as plain assistant content instead of being dropped.
    """
    if not text or _TOOL_CALL_OPEN not in text:
        return [], text
    calls: list[dict] = []
    spans: list[tuple[int, int]] = []
    for m in _TOOL_CALL_RE.finditer(text):
        body = m.group(1).strip()
        if body.startswith("\x60\x60\x60"):
            body = re.sub(r"^\x60\x60\x60(?:json)?\s*", "", body)
            body = re.sub(r"\s*\x60\x60\x60$", "", body)
        try:
            obj = json.loads(body)
        except ValueError:
            continue
        objs = obj if isinstance(obj, list) else [obj]
        parsed = [c for c in (_coerce_tool_call(o) for o in objs) if c is not None]
        if parsed:
            calls.extend(parsed)
            spans.append((m.start(), m.end()))
    if not calls:
        tail_start = text.rfind(_TOOL_CALL_OPEN)
        tail = text[tail_start + len(_TOOL_CALL_OPEN):].strip()
        try:
            obj = json.loads(tail)
        except ValueError:
            obj = None
        call = _coerce_tool_call(obj) if obj is not None else None
        if call is None:
            return [], text
        calls.append(call)
        spans.append((tail_start, len(text)))
    pieces = []
    prev = 0
    for s, e in spans:
        pieces.append(text[prev:s])
        prev = e
    pieces.append(text[prev:])
    content = "".join(pieces).strip()
    return calls, (content or None)


def extract_json_object(text: str) -> tuple[str, bool]:
    """Return (text, valid). Strips markdown fences and extracts the first JSON object if needed."""
    s = (text or "").strip()
    if s.startswith("\x60\x60\x60"):
        s = re.sub(r"^\x60\x60\x60(?:json)?\s*", "", s)
        s = re.sub(r"\s*\x60\x60\x60\s*$", "", s).strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return json.dumps(obj, ensure_ascii=False), True
    except ValueError:
        pass
    start = s.find("{")
    if start >= 0:
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(s)):
            ch = s[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(s[start : i + 1])
                    except ValueError:
                        break
                    if isinstance(obj, dict):
                        return json.dumps(obj, ensure_ascii=False), True
                    break
    return text, False


def normalize_stop_sequences(stop) -> list[str]:
    """Normalize an OpenAI-style 'stop' field (None | str | list[str]) into a list of non-empty strings."""
    if stop is None:
        return []
    if isinstance(stop, str):
        return [stop] if stop else []
    if isinstance(stop, (list, tuple)):
        if len(stop) > 4:
            raise ValueError("'stop' supports at most 4 sequences")
        out = []
        for item in stop:
            if not isinstance(item, str):
                raise ValueError("'stop' must be a string or a list of strings")
            if item:
                out.append(item)
        return out
    raise ValueError("'stop' must be a string, a list of strings, or null")


class StopSequenceFilter:
    """Incrementally trim generated text at the first occurrence of any stop sequence.

    Works for both non-streaming (push the full text once, then flush) and streaming
    output. During streaming it holds back up to max(len(stop)) - 1 trailing characters
    so that a stop sequence split across chunks is never leaked to the client.
    Once a stop sequence is matched, stopped is True and all later text is dropped.
    """

    def __init__(self, stop=None):
        self.stops = normalize_stop_sequences(stop)
        self.hold = max((len(x) for x in self.stops), default=1) - 1
        self.buffer = ""
        self.stopped = False
        self.matched: str | None = None

    def _find(self):
        best = None
        for seq in self.stops:
            idx = self.buffer.find(seq)
            if idx >= 0 and (best is None or idx < best[0] or (idx == best[0] and len(seq) > len(best[1]))):
                best = (idx, seq)
        return best

    def push(self, text: str) -> str:
        """Add newly generated text and return the portion that is safe to emit."""
        if self.stopped or not text:
            return ""
        self.buffer += text
        if not self.stops:
            out, self.buffer = self.buffer, ""
            return out
        hit = self._find()
        if hit is not None:
            out = self.buffer[: hit[0]]
            self.buffer = ""
            self.stopped = True
            self.matched = hit[1]
            return out
        if len(self.buffer) <= self.hold:
            return ""
        if self.hold == 0:
            out, self.buffer = self.buffer, ""
            return out
        out = self.buffer[: -self.hold]
        self.buffer = self.buffer[-self.hold :]
        return out

    def flush(self) -> str:
        """Return any held-back text at end of generation (empty if a stop sequence matched)."""
        if self.stopped:
            self.buffer = ""
            return ""
        out, self.buffer = self.buffer, ""
        return out

    @staticmethod
    def trim(text: str, stop=None) -> tuple[str, bool]:
        """Non-streaming helper: return (text trimmed before the earliest stop sequence, matched?)."""
        f = StopSequenceFilter(stop)
        out = f.push(text)
        out += f.flush()
        return out, f.stopped


def parse_chat_completion_request(payload: dict, default_model: str) -> dict:
    """Validate and normalize a POST /v1/chat/completions JSON body."""
    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object")
    messages = payload.get("messages")
    if not isinstance(messages, list) or len(messages) == 0:
        raise ValueError("'messages' must be a non-empty list of chat message objects")
    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict) or "role" not in msg:
            raise ValueError(f"messages[{idx}] must be an object with 'role' and 'content'")
        if "content" not in msg and not (msg.get("role") == "assistant" and msg.get("tool_calls")):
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
        if isinstance(seed, bool):
            raise ValueError("'seed' must be an integer or null")
        try:
            seed = int(seed)
        except (TypeError, ValueError) as exc:
            raise ValueError("'seed' must be an integer or null") from exc

    raw_rp = payload.get("repetition_penalty", 1.0)
    if raw_rp is None:
        raw_rp = 1.0
    try:
        repetition_penalty = float(raw_rp)
    except (TypeError, ValueError) as exc:
        raise ValueError("'repetition_penalty' must be a number") from exc
    if not (repetition_penalty > 0.0) or repetition_penalty != repetition_penalty:
        raise ValueError(f"'repetition_penalty' must be > 0, got {raw_rp!r}")

    raw_pp = payload.get("presence_penalty", 0.0)
    if raw_pp is None:
        raw_pp = 0.0
    if isinstance(raw_pp, bool):
        raise ValueError("'presence_penalty' must be a number in [-2.0, 2.0]")
    try:
        presence_penalty = float(raw_pp)
    except (TypeError, ValueError) as exc:
        raise ValueError("'presence_penalty' must be a number in [-2.0, 2.0]") from exc
    if presence_penalty != presence_penalty or not (-2.0 <= presence_penalty <= 2.0):
        raise ValueError(f"'presence_penalty' must be in [-2.0, 2.0], got {raw_pp!r}")

    raw_fp = payload.get("frequency_penalty", 0.0)
    if raw_fp is None:
        raw_fp = 0.0
    if isinstance(raw_fp, bool):
        raise ValueError("'frequency_penalty' must be a number in [-2.0, 2.0]")
    try:
        frequency_penalty = float(raw_fp)
    except (TypeError, ValueError) as exc:
        raise ValueError("'frequency_penalty' must be a number in [-2.0, 2.0]") from exc
    if frequency_penalty != frequency_penalty or not (-2.0 <= frequency_penalty <= 2.0):
        raise ValueError(f"'frequency_penalty' must be in [-2.0, 2.0], got {raw_fp!r}")

    raw_lora_id = payload.get("lora_id", None)
    if raw_lora_id is None or raw_lora_id == "":
        lora_id = None
    elif isinstance(raw_lora_id, str):
        lora_id = raw_lora_id.strip() or None
    else:
        raise ValueError("'lora_id' must be a string or null")

    raw_stream_opts = payload.get("stream_options")
    if raw_stream_opts is None:
        include_usage = False
    elif isinstance(raw_stream_opts, dict):
        include_usage = bool(raw_stream_opts.get("include_usage", False))
    else:
        raise ValueError("'stream_options' must be an object or null")

    raw_lp = payload.get("logprobs", False)
    if raw_lp is None:
        logprobs = False
    elif isinstance(raw_lp, bool):
        logprobs = raw_lp
    else:
        raise ValueError("'logprobs' must be a boolean for /v1/chat/completions")

    raw_top_lp = payload.get("top_logprobs", None)
    if raw_top_lp is None:
        top_logprobs = 0
    elif isinstance(raw_top_lp, bool) or not isinstance(raw_top_lp, int):
        raise ValueError("'top_logprobs' must be an integer between 0 and 20")
    else:
        if not (0 <= raw_top_lp <= 20):
            raise ValueError(f"'top_logprobs' must be between 0 and 20, got {raw_top_lp}")
        if raw_top_lp > 0 and not logprobs:
            raise ValueError("'top_logprobs' requires 'logprobs' to be true")
        top_logprobs = int(raw_top_lp)

    raw_n = payload.get("n", 1)
    if raw_n is None:
        n = 1
    elif isinstance(raw_n, bool) or not isinstance(raw_n, int):
        raise ValueError("'n' must be an integer between 1 and 8")
    else:
        if not (1 <= raw_n <= 8):
            raise ValueError(f"'n' must be between 1 and 8, got {raw_n}")
        n = int(raw_n)

    stop = normalize_stop_sequences(payload.get("stop"))
    tools = _normalize_tools(payload.get("tools"))
    tool_choice = normalize_tool_choice(payload.get("tool_choice"), tools)
    raw_rf = payload.get("response_format")
    response_format = normalize_response_format(raw_rf)
    json_schema = extract_response_format_schema(raw_rf)

    return {
        "model": model,
        "lora_id": lora_id,
        "messages": messages,
        "stop": stop,
        "tools": tools,
        "tool_choice": tool_choice,
        "response_format": response_format,
        "raw_response_format": raw_rf if isinstance(raw_rf, dict) else ({"type": response_format} if response_format != "text" else None),
        "json_schema": json_schema,
        "n": n,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "stream": stream,
        "stream_options": {"include_usage": include_usage},
        "include_usage": include_usage,
        "seed": seed,
        "repetition_penalty": repetition_penalty,
        "presence_penalty": presence_penalty,
        "frequency_penalty": frequency_penalty,
        "logprobs": logprobs,
        "top_logprobs": top_logprobs,
    }


def parse_completion_request(payload: dict, default_model: str) -> dict:
    """Validate and normalize a POST /v1/completions JSON body into chat-style request fields."""
    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object")
    prompt = payload.get("prompt")
    if isinstance(prompt, list):
        if len(prompt) == 1 and isinstance(prompt[0], str):
            prompt = prompt[0]
        elif prompt and all(isinstance(t, int) for t in prompt):
            prompt = [int(t) for t in prompt]
        else:
            raise ValueError("'prompt' must be a string, a single-element string list, or a list of token ids")
    if not isinstance(prompt, (str, list)) or (isinstance(prompt, str) and prompt == ""):
        raise ValueError("'prompt' must be a non-empty string or a list of token ids")

    raw_lp = payload.get("logprobs", None)
    if raw_lp is None or raw_lp is False:
        comp_logprobs = False
        comp_top_lp = 0
    elif raw_lp is True:
        comp_logprobs = True
        comp_top_lp = 1
    elif isinstance(raw_lp, int):
        if not (0 <= raw_lp <= 20):
            raise ValueError(f"'logprobs' must be between 0 and 20 for /v1/completions, got {raw_lp}")
        comp_logprobs = raw_lp > 0
        comp_top_lp = int(raw_lp)
    else:
        raise ValueError("'logprobs' must be an integer between 0 and 20 or null for /v1/completions")

    base = dict(payload)
    base["messages"] = [{"role": "user", "content": ""}]
    base["logprobs"] = False
    base.pop("top_logprobs", None)
    req = parse_chat_completion_request(base, default_model)
    req.pop("messages", None)
    req["prompt"] = prompt
    req["endpoint"] = "completions"
    req["logprobs"] = comp_logprobs
    req["top_logprobs"] = comp_top_lp
    return req


def _decode_token_piece(tokenizer, token_id: int) -> str:
    """Decode a single token id to its text piece for logprobs."""
    try:
        return str(tokenizer.decode([int(token_id)], skip_special_tokens=False))
    except TypeError:
        return str(tokenizer.decode([int(token_id)]))


def _build_token_logprob_entry(
    tokenizer,
    token_id: int,
    token_logprob: float,
    top_pairs: list[tuple[int, float]],
) -> dict:
    """Build one OpenAI chat.completions logprobs.content item."""
    tok_str = _decode_token_piece(tokenizer, token_id)
    top_list = []
    for alt_id, alt_lp in top_pairs:
        alt_str = _decode_token_piece(tokenizer, alt_id)
        top_list.append(
            {
                "token": alt_str,
                "logprob": float(alt_lp),
                "bytes": list(alt_str.encode("utf-8")),
            }
        )
    return {
        "token": tok_str,
        "logprob": float(token_logprob),
        "bytes": list(tok_str.encode("utf-8")),
        "top_logprobs": top_list,
    }


def _format_logprobs_payload(entries: list[dict] | None, *, completion: bool) -> dict | None:
    """Convert internal per-token logprob entries to OpenAI chat or text completion logprobs."""
    if entries is None:
        return None
    if completion:
        return {
            "tokens": [e["token"] for e in entries],
            "token_logprobs": [float(e["logprob"]) for e in entries],
            "top_logprobs": [
                {item["token"]: float(item["logprob"]) for item in e.get("top_logprobs", [])}
                for e in entries
            ],
        }
    return {"content": entries}


def build_completion_response(
    *,
    completion_id: str,
    created: int,
    model: str,
    content: str = "",
    finish_reason: str = "stop",
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    ttft_ms: float | None = None,
    total_ms: float | None = None,
    tok_per_s: float | None = None,
    cached_tokens: int = 0,
    completion: bool = False,
    tool_calls: list[dict] | None = None,
    logprobs: dict | None = None,
    choices: list[dict] | None = None,
) -> dict:
    """Build a standard OpenAI chat.completion (or text_completion) JSON response dict."""
    if choices is not None:
        out_choices = choices
    elif completion:
        out_choices = [{"index": 0, "text": content, "logprobs": logprobs, "finish_reason": finish_reason}]
    else:
        message = {"role": "assistant", "content": content}
        if tool_calls:
            message["tool_calls"] = tool_calls
        choice = {
            "index": 0,
            "message": message,
            "finish_reason": finish_reason,
        }
        if logprobs is not None:
            choice["logprobs"] = logprobs
        out_choices = [choice]
    resp = {
        "id": completion_id,
        "object": "text_completion" if completion else "chat.completion",
        "created": int(created),
        "model": model,
        "choices": out_choices,
        "usage": {
            "prompt_tokens": int(prompt_tokens),
            "completion_tokens": int(completion_tokens),
            "total_tokens": int(prompt_tokens) + int(completion_tokens),
            "prompt_tokens_details": {"cached_tokens": int(cached_tokens)},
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
    completion: bool = False,
    text: str | None = None,
    logprobs: dict | None = None,
    choices: list[dict] | None = None,
    choice_index: int = 0,
) -> str:
    """Format one OpenAI chat.completion.chunk (or text_completion) SSE frame."""
    if choices is not None:
        out_choices = choices
    elif completion:
        out_choices = [{"index": int(choice_index), "text": text or "", "logprobs": logprobs, "finish_reason": finish_reason}]
    else:
        choice = {
            "index": int(choice_index),
            "delta": delta,
            "finish_reason": finish_reason,
        }
        if logprobs is not None:
            choice["logprobs"] = logprobs
        out_choices = [choice]
    chunk = {
        "id": completion_id,
        "object": "text_completion" if completion else "chat.completion.chunk",
        "created": int(created),
        "model": model,
        "choices": out_choices,
    }
    if usage is not None:
        chunk["usage"] = usage
    return f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"



def _checkpoint_base_model(checkpoint_dir: str, model_name: str | None) -> str | None:
    """Best-effort base model id recorded in a serving checkpoint."""
    if model_name:
        return model_name
    manifest_path = os.path.join(checkpoint_dir, "w4a16_config.json")
    if os.path.isfile(manifest_path):
        with open(manifest_path) as f:
            manifest = json.load(f)
        meta = manifest.get("meta") or {}
        for key in ("base_model", "model_name", "model"):
            if meta.get(key):
                return str(meta[key])
        cfg = manifest.get("model_config") or {}
        if cfg.get("_name_or_path"):
            return str(cfg["_name_or_path"])
    cfg_path = os.path.join(checkpoint_dir, "config.json")
    if os.path.isfile(cfg_path):
        with open(cfg_path) as f:
            cfg = json.load(f)
        if cfg.get("_name_or_path"):
            return str(cfg["_name_or_path"])
    return None


def save_serving_checkpoint(
    model,
    tokenizer,
    path: str,
    *,
    base_model: str | None = None,
    meta: dict | None = None,
) -> dict:
    """Save packed W4A16 weights plus config.json and tokenizer files for --checkpoint serving.

    The directory can later be passed to W4A16ServerEngine.from_checkpoint or
    w4a16-serve --checkpoint without loading the original fp16 weights.
    """
    import w4a16_triton as w4

    info = dict(meta or {})
    if base_model and "base_model" not in info:
        info["base_model"] = base_model
    manifest = w4.save_w4a16_checkpoint(model, path, meta=info or None)
    cfg = getattr(model, "config", None)
    if cfg is not None and hasattr(cfg, "save_pretrained"):
        cfg.save_pretrained(path)
    elif cfg is not None and hasattr(cfg, "to_dict"):
        with open(os.path.join(path, "config.json"), "w") as f:
            json.dump(cfg.to_dict(), f, indent=1)
    if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(path)
    gen = getattr(model, "generation_config", None)
    if gen is not None and hasattr(gen, "save_pretrained"):
        try:
            gen.save_pretrained(path)
        except Exception:
            pass
    return manifest


@dataclass
class _BatchRequest:
    req: dict
    input_ids: list[int]
    max_new: int
    stop_filter: StopSequenceFilter
    tools_active: bool
    json_mode: bool
    buffered: bool
    out_queue: queue.Queue
    enqueued_at: float
    cancel_event: threading.Event
    json_schema: dict | None = None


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
        prefix_cache: bool = True,
        max_batch_size: int = 1,
        batch_wait_ms: float = 10.0,
        dtype: str | None = None,
        continuous_batching: bool = True,
        request_timeout_s: float = 0.0,
        speculative_ngram: bool = False,
        speculative_k: int = 5,
        paged_continuous_batching: bool = False,
        max_num_blocks: int | None = None,
        cb_prefill_chunk_size: int = 256,
        cb_cuda_graph: bool = True,
        cb_cuda_graph_buckets: tuple[int, ...] | list[int] | None = None,
        lora_adapters: dict[str, str] | None = None,
    ):
        max_batch_size = int(max_batch_size)
        if max_batch_size < 1:
            raise ValueError(f"max_batch_size must be >= 1, got {max_batch_size}")
        batch_wait_ms = float(batch_wait_ms)
        if batch_wait_ms < 0.0:
            raise ValueError(f"batch_wait_ms must be >= 0, got {batch_wait_ms}")
        self.decoder = decoder
        self.prefix_cache = bool(prefix_cache)
        self.max_batch_size = max_batch_size
        self.batch_wait_ms = batch_wait_ms
        self.continuous_batching = bool(continuous_batching)
        self.request_timeout_s = max(0.0, float(request_timeout_s or 0.0))
        self.speculative_ngram = bool(speculative_ngram)
        self.speculative_k = max(1, int(speculative_k))
        self._spec_decoder = None
        self.paged_continuous_batching = bool(paged_continuous_batching)
        self.max_num_blocks = max_num_blocks
        self.cb_prefill_chunk_size = int(cb_prefill_chunk_size)
        self.cb_cuda_graph = bool(cb_cuda_graph)
        self.cb_cuda_graph_buckets = (
            tuple(int(x) for x in cb_cuda_graph_buckets)
            if cb_cuda_graph_buckets is not None
            else None
        )
        self._lora_manager = None
        model_for_lora = getattr(decoder, "model", None)
        if model_for_lora is not None and hasattr(model_for_lora, "named_modules"):
            import w4a16_triton as _w4_lm
            self._lora_manager = _w4_lm.attach_lora_manager(model_for_lora)
        self._cb_engine = None
        self._cb_pending: deque = deque()
        self._cb_active_items: dict[str, dict] = {}
        self._cb_cond = threading.Condition()
        self._cb_stop = False
        self._cb_thread: threading.Thread | None = None
        if dtype is None:
            inferred = "fp16"
            model_obj = getattr(decoder, "model", None)
            if model_obj is not None and hasattr(model_obj, "parameters"):
                try:
                    import torch
                    for p in model_obj.parameters():
                        if p.is_floating_point():
                            inferred = "bf16" if p.dtype == torch.bfloat16 else "fp16"
                            break
                except Exception:
                    pass
            self.dtype = inferred
        else:
            self.dtype = "bf16" if str(dtype).lower() in ("bf16", "bfloat16") else "fp16"
        self.tokenizer = tokenizer
        self.model_name = model_name
        self.group_size = group_size
        self.created = int(time.time())
        self._lock = threading.Lock()
        self._started_monotonic = time.perf_counter()
        self._metrics_lock = threading.Lock()
        self._requests_total = 0
        self._requests_streaming = 0
        self._prompt_tokens_total = 0
        self._cached_tokens_total = 0
        self._completion_tokens_total = 0
        self._ttft_ms_sum = 0.0
        self._decode_seconds_sum = 0.0
        self._decode_tokens_total = 0
        self._batches_total = 0
        self._batch_size_sum = 0
        self._active_requests = 0
        self._prefix_cache_hits_total = 0
        self._prefix_cache_misses_total = 0
        self._slot_refills_total = 0
        self._cancelled_requests_total = 0
        self.loaded_from_checkpoint = False
        self.checkpoint_format: str | None = None
        self._closed = False
        self._pending: deque[_BatchRequest] = deque()
        self._queue_cond = threading.Condition()
        self._stop_batcher = False
        self._batcher_thread: threading.Thread | None = None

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
        if self.paged_continuous_batching:
            import w4a16_triton as _w4
            self._cb_engine = _w4.ContinuousBatchingEngine(
                self.decoder.model,
                tokenizer=self.tokenizer,
                max_batch_size=self.max_batch_size,
                max_num_blocks=self.max_num_blocks,
                kv_cache_dtype=getattr(self.decoder, "kv_cache_dtype", "fp16"),
                kv_quant_mode=getattr(self.decoder, "kv_quant_mode", "asymmetric"),
                kv_group_size=getattr(self.decoder, "kv_group_size", None),
                enable_prefix_caching=self.prefix_cache,
                prefill_chunk_size=self.cb_prefill_chunk_size,
                eos_token_id=self.eos_token_ids or None,
                enable_cuda_graph=self.cb_cuda_graph,
                cuda_graph_batch_sizes=self.cb_cuda_graph_buckets,
                cuda_graph_capture_mode="eager",
                lora_manager=self._lora_manager,
            )
            self._cb_thread = threading.Thread(
                target=self._cb_worker_loop,
                name="w4a16-paged-cb-worker",
                daemon=True,
            )
            self._cb_thread.start()
        elif self.max_batch_size > 1:
            self._batcher_thread = threading.Thread(
                target=self._batcher_loop,
                name="w4a16-micro-batcher",
                daemon=True,
            )
            self._batcher_thread.start()
        if lora_adapters:
            for _aname, _apath in lora_adapters.items():
                self.load_lora(_aname, _apath)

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
        prefix_cache: bool = True,
        prefill_chunk_size: int | None = 32,
        max_batch_size: int = 1,
        batch_wait_ms: float = 10.0,
        continuous_batching: bool = True,
        request_timeout_s: float = 0.0,
        fuse_all: bool = False,
        speculative_ngram: bool = False,
        speculative_k: int = 5,
        paged_continuous_batching: bool = False,
        max_num_blocks: int | None = None,
        cb_prefill_chunk_size: int = 256,
        cb_cuda_graph: bool = True,
        cb_cuda_graph_buckets: tuple[int, ...] | list[int] | None = None,
        lora_adapters: dict[str, str] | None = None,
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
                model, _ = w4.quantize_model_w4a16(model, group_size=group_size, fuse_all=fuse_all)
                effective_group_size = int(group_size)
            else:
                effective_group_size = 0

        decoder = w4.CUDAGraphDecoder(
            model,
            batch_size=1 if paged_continuous_batching else int(max_batch_size),
            max_cache_len=max_cache_len,
            device=device,
            kv_cache_dtype=kv_cache_dtype,
            kv_quant_mode=kv_quant_mode,
            kv_group_size=kv_group_size,
            **({"prefill_chunk_size": prefill_chunk_size} if hasattr(w4, "plan_prefill_steps") else {}),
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
            prefix_cache=prefix_cache,
            max_batch_size=max_batch_size,
            batch_wait_ms=batch_wait_ms,
            dtype=dtype,
            continuous_batching=continuous_batching,
            request_timeout_s=request_timeout_s,
            speculative_ngram=speculative_ngram,
            speculative_k=speculative_k,
            paged_continuous_batching=paged_continuous_batching,
            max_num_blocks=max_num_blocks,
            cb_prefill_chunk_size=cb_prefill_chunk_size,
            cb_cuda_graph=cb_cuda_graph,
            cb_cuda_graph_buckets=cb_cuda_graph_buckets,
            lora_adapters=lora_adapters,
        )


    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_dir: str,
        *,
        model_name: str | None = None,
        group_size: int = 128,
        max_cache_len: int = 2048,
        kv_cache_dtype: str = "fp16",
        kv_quant_mode: str = "asymmetric",
        kv_group_size: int | None = None,
        dtype: str = "fp16",
        device: str = "cuda",
        prefix_cache: bool = True,
        prefill_chunk_size: int | None = 32,
        max_batch_size: int = 1,
        batch_wait_ms: float = 10.0,
        revision: str | None = None,
        continuous_batching: bool = True,
        request_timeout_s: float = 0.0,
        fuse_all: bool = False,
        speculative_ngram: bool = False,
        speculative_k: int = 5,
        paged_continuous_batching: bool = False,
        max_num_blocks: int | None = None,
        cb_prefill_chunk_size: int = 256,
        cb_cuda_graph: bool = True,
        cb_cuda_graph_buckets: tuple[int, ...] | list[int] | None = None,
        lora_adapters: dict[str, str] | None = None,
    ) -> "W4A16ServerEngine":
        """Load a pre-quantized W4A16 checkpoint directly onto the GPU.

        Accepts either a local directory or a HuggingFace Hub repo ID (e.g.
        'org/model-awq'), resolved via huggingface_hub.snapshot_download.
        Builds the architecture on the meta device (build_model_skeleton) and
        calls load_w4a16_checkpoint(..., device=device), so the dense fp16
        weights are never materialized on the GPU.
        """
        import torch
        from transformers import AutoConfig, AutoTokenizer
        import w4a16_triton as w4

        orig_checkpoint_id = checkpoint_dir
        resolved_dir = w4.resolve_checkpoint_path(checkpoint_dir, revision=revision)
        checkpoint_dir = os.path.abspath(resolved_dir)
        if not os.path.isdir(checkpoint_dir):
            raise FileNotFoundError(f"checkpoint directory not found: {checkpoint_dir}")
        ckpt_format = w4.detect_checkpoint_format(checkpoint_dir)
        if model_name is None and w4._looks_like_hf_repo_id(orig_checkpoint_id):
            model_name = orig_checkpoint_id

        torch_dtype = torch.bfloat16 if dtype == "bf16" else torch.float16
        base = _checkpoint_base_model(checkpoint_dir, model_name)
        has_local_config = os.path.isfile(os.path.join(checkpoint_dir, "config.json"))
        has_local_tok = any(
            os.path.isfile(os.path.join(checkpoint_dir, name))
            for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json")
        )
        tok_src = checkpoint_dir if has_local_tok else base
        if tok_src is None:
            raise ValueError(
                "checkpoint has no tokenizer files and no recorded base model; pass model_name"
            )
        tokenizer = AutoTokenizer.from_pretrained(tok_src)

        if ckpt_format in ("awq", "gptq"):
            model = w4.from_checkpoint(checkpoint_dir, device=device, dtype=torch_dtype)
        else:
            if has_local_config:
                cfg = AutoConfig.from_pretrained(checkpoint_dir)
                model = w4.build_model_skeleton(cfg, dtype=torch_dtype)
            elif base is not None:
                model = w4.build_model_skeleton(base, dtype=torch_dtype)
            else:
                with open(os.path.join(checkpoint_dir, "w4a16_config.json")) as f:
                    manifest = json.load(f)
                if not manifest.get("model_config"):
                    raise ValueError("checkpoint has no config.json, base model id, or embedded model_config")
                from transformers import AutoConfig as _AC
                cfg = _AC.for_model(manifest["model_config"].get("model_type"))
                # fall back: construct from dict if supported
                try:
                    cfg = type(cfg).from_dict(manifest["model_config"])
                except Exception:
                    pass
                model = w4.build_model_skeleton(cfg, dtype=torch_dtype)
            model = w4.load_w4a16_checkpoint(model, checkpoint_dir, device=device, dtype=torch_dtype)

        detected_gs = next(
            (m.group_size for m in model.modules() if isinstance(m, w4.W4A16Linear)),
            group_size,
        )

        decoder = w4.CUDAGraphDecoder(
            model,
            batch_size=1 if paged_continuous_batching else int(max_batch_size),
            max_cache_len=max_cache_len,
            device=device,
            kv_cache_dtype=kv_cache_dtype,
            kv_quant_mode=kv_quant_mode,
            kv_group_size=kv_group_size,
            **({"prefill_chunk_size": prefill_chunk_size} if hasattr(w4, "plan_prefill_steps") else {}),
        )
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

        engine = cls(
            decoder=decoder,
            tokenizer=tokenizer,
            model_name=base or os.path.basename(checkpoint_dir.rstrip("/")),
            group_size=detected_gs,
            eos_token_ids=tuple(eos_set),
            prefix_cache=prefix_cache,
            max_batch_size=max_batch_size,
            batch_wait_ms=batch_wait_ms,
            dtype=dtype,
            continuous_batching=continuous_batching,
            request_timeout_s=request_timeout_s,
            speculative_ngram=speculative_ngram,
            speculative_k=speculative_k,
            paged_continuous_batching=paged_continuous_batching,
            max_num_blocks=max_num_blocks,
            cb_prefill_chunk_size=cb_prefill_chunk_size,
            cb_cuda_graph=cb_cuda_graph,
            cb_cuda_graph_buckets=cb_cuda_graph_buckets,
            lora_adapters=lora_adapters,
        )
        engine.loaded_from_checkpoint = True
        engine.checkpoint_format = ckpt_format
        engine.checkpoint_dir = checkpoint_dir
        return engine

    def load_lora(self, name: str, path: str) -> dict:
        """Dynamically load a PEFT LoRA adapter from disk into the live engine."""
        if self._lora_manager is None:
            raise ValueError("Model does not support LoRA adapters")
        if not name or not str(name).strip():
            raise ValueError("Adapter 'name' must be a non-empty string")
        if not path or not str(path).strip():
            raise ValueError("Adapter 'path' must be a non-empty string")
        lock = self._cb_cond if self._cb_engine is not None else self._lock
        with lock:
            adapter = self._lora_manager.load_adapter(str(name).strip(), str(path).strip())
            return {
                "status": "loaded",
                "name": adapter.name,
                "rank": adapter.rank,
                "alpha": adapter.alpha,
                "target_modules": list(adapter.target_modules),
                "memory_mib": round(adapter.memory_bytes() / (1024 * 1024), 4),
            }

    def unload_lora(self, name: str) -> bool:
        """Dynamically unload a LoRA adapter by name. Returns True if unloaded."""
        if self._lora_manager is None:
            return False
        lock = self._cb_cond if self._cb_engine is not None else self._lock
        with lock:
            return self._lora_manager.unload_adapter(str(name).strip())

    def resolve_lora_id(self, model_id: str | None) -> str | None:
        """Map an OpenAI request 'model' string to a loaded LoRA adapter name, or None for base."""
        if not model_id or self._lora_manager is None:
            return None
        mid = str(model_id).strip()
        if mid == self.model_name:
            return None
        if self._lora_manager.has_adapter(mid):
            return mid
        prefix = f"{self.model_name}:"
        if mid.startswith(prefix):
            suffix = mid[len(prefix):]
            if self._lora_manager.has_adapter(suffix):
                return suffix
        return None

    def resolve_request_lora_id(self, req: dict) -> str | None:
        """Resolve LoRA from explicit ``lora_id`` or ``model`` (``<base>:<lora_id>`` / adapter name)."""
        explicit = req.get("lora_id")
        if explicit is not None and str(explicit).strip() != "":
            lid = str(explicit).strip()
            if self._lora_manager is None or not self._lora_manager.has_adapter(lid):
                raise ValueError(f"Unknown LoRA adapter: {lid!r}")
            return lid
        return self.resolve_lora_id(req.get("model"))

    def health_info(self) -> dict:
        info = {
            "status": "ok",
            "model": self.model_name,
            "dtype": self.dtype,
            "kv_cache_dtype": getattr(self.decoder, "kv_cache_dtype", "fp16"),
            "kv_quant_mode": getattr(self.decoder, "kv_quant_mode", "asymmetric"),
            "kv_group_size": getattr(self.decoder, "kv_group_size", None),
            "group_size": self.group_size,
            "max_cache_len": getattr(self.decoder, "max_cache_len", 0),
            "prefix_cache": self.prefix_cache,
            "prefill_chunk_size": self.cb_prefill_chunk_size if self.paged_continuous_batching else getattr(self.decoder, "prefill_chunk_size", None),
            "checkpoint_format": self.checkpoint_format,
            "max_batch_size": self.max_batch_size,
            "batch_wait_ms": self.batch_wait_ms,
            "continuous_batching": bool(self.paged_continuous_batching or (self.max_batch_size > 1 and self.continuous_batching)),
            "paged_continuous_batching": self.paged_continuous_batching,
            "speculative_ngram": self.speculative_ngram,
            "speculative_k": self.speculative_k,
            "lora_adapters": self._lora_manager.list_adapters() if self._lora_manager is not None else [],
            "lora_memory_mib": (
                round(self._lora_manager.total_memory_bytes() / (1024 * 1024), 4)
                if self._lora_manager is not None
                else 0.0
            ),
        }
        if self._cb_engine is not None:
            with self._cb_cond:
                st_cb = self._cb_engine.stats()
            info.update({
                "active_requests": st_cb.active_requests,
                "waiting_requests": st_cb.waiting_requests,
                "kv_blocks_used": st_cb.kv_blocks_used,
                "kv_blocks_cached": st_cb.kv_blocks_cached,
                "kv_blocks_free": st_cb.kv_blocks_free,
                "kv_blocks_total": st_cb.kv_blocks_total,
                "prefix_cache_hit_rate": st_cb.prefix_cache_hit_rate,
                "cuda_graph_enabled": st_cb.cuda_graph_enabled,
                "cuda_graph_buckets": list(st_cb.cuda_graph_buckets),
                "cuda_graph_decode_steps": st_cb.cuda_graph_decode_steps,
                "eager_decode_steps": st_cb.eager_decode_steps,
            })
        return info

    def models_info(self) -> dict:
        data = [
            {
                "id": self.model_name,
                "object": "model",
                "created": self.created,
                "owned_by": "w4a16-triton",
            }
        ]
        if self._lora_manager is not None:
            for aname in self._lora_manager.list_adapters():
                data.append(
                    {
                        "id": aname,
                        "object": "model",
                        "created": self.created,
                        "owned_by": "w4a16-triton",
                        "parent": self.model_name,
                    }
                )
        return {"object": "list", "data": data}

    def stream_chat(
        self,
        req: dict,
        *,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[dict]:
        """Yield incremental text deltas and a final summary event."""
        import torch

        if cancel_event is None:
            cancel_event = threading.Event()

        if isinstance(req.get("prompt"), list):
            input_ids = torch.tensor([[int(t) for t in req["prompt"]]], dtype=torch.long)
        elif isinstance(req.get("prompt"), str):
            input_ids = self.tokenizer(req["prompt"], return_tensors="pt")["input_ids"]
        else:
            prompt = format_chat_prompt(
                req["messages"],
                self.tokenizer,
                tools=req.get("tools"),
                tool_choice=req.get("tool_choice", "auto"),
                response_format=req.get("response_format", "text"),
                json_schema=req.get("json_schema"),
            )
            input_ids = self.tokenizer(prompt, return_tensors="pt")["input_ids"]
        prompt_tokens = int(input_ids.shape[1])
        stop_filter = StopSequenceFilter(req.get("stop"))
        tools_active = bool(req.get("tools")) and req.get("tool_choice", "auto") != "none" and not isinstance(req.get("prompt"), (str, list))
        json_mode = req.get("response_format", "text") in ("json_object", "json_schema") and not isinstance(req.get("prompt"), (str, list))
        buffered = tools_active or json_mode
        buffered_parts: list[str] = []

        max_cache_len = int(self.decoder.max_cache_len)
        if prompt_tokens >= max_cache_len:
            raise ValueError(
                f"Prompt length ({prompt_tokens}) must be < max_cache_len ({max_cache_len})"
            )
        max_new = min(int(req["max_tokens"]), max_cache_len - prompt_tokens)

        if self._cb_engine is not None:
            if self._closed:
                raise RuntimeError("W4A16ServerEngine has been closed")
            item = _BatchRequest(
                req=req,
                input_ids=[int(t) for t in input_ids[0].tolist()],
                max_new=max_new,
                stop_filter=stop_filter,
                tools_active=tools_active,
                json_mode=json_mode,
                buffered=buffered,
                out_queue=queue.Queue(),
                enqueued_at=time.perf_counter(),
                cancel_event=cancel_event,
                json_schema=req.get("json_schema"),
            )
            with self._cb_cond:
                self._cb_pending.append(item)
                self._cb_cond.notify()
            finished_cleanly = False
            try:
                yield {"type": "start", "prompt_tokens": prompt_tokens}
                while True:
                    ev = item.out_queue.get()
                    if ev["type"] == "error":
                        finished_cleanly = True
                        raise ev["error"]
                    yield ev
                    if ev["type"] == "done":
                        finished_cleanly = True
                        return
            finally:
                if not finished_cleanly:
                    cancel_event.set()
                    with self._cb_cond:
                        self._cb_cond.notify()

        if self.max_batch_size > 1:
            if self._closed:
                raise RuntimeError("W4A16ServerEngine has been closed")
            item = _BatchRequest(
                req=req,
                input_ids=[int(t) for t in input_ids[0].tolist()],
                max_new=max_new,
                stop_filter=stop_filter,
                tools_active=tools_active,
                json_mode=json_mode,
                buffered=buffered,
                out_queue=queue.Queue(),
                enqueued_at=time.perf_counter(),
                cancel_event=cancel_event,
                json_schema=req.get("json_schema"),
            )
            with self._queue_cond:
                self._pending.append(item)
                self._queue_cond.notify()
            finished_cleanly = False
            try:
                yield {"type": "start", "prompt_tokens": prompt_tokens}
                while True:
                    ev = item.out_queue.get()
                    if ev["type"] == "error":
                        finished_cleanly = True
                        raise ev["error"]
                    yield ev
                    if ev["type"] == "done":
                        finished_cleanly = True
                        return
            finally:
                if not finished_cleanly:
                    cancel_event.set()

        do_sample = float(req["temperature"]) > 0.0

        eos_set = set(self.eos_token_ids)
        generated_ids: list[int] = []
        emitted_text = ""
        finish_reason = "length"

        want_logprobs = bool(req.get("logprobs", False))
        top_logprobs = int(req.get("top_logprobs", 0) or 0)
        logprob_entries: list[dict] | None = [] if want_logprobs else None

        yield {"type": "start", "prompt_tokens": prompt_tokens}

        with self._metrics_lock:
            self._active_requests += 1
        try:
          with self._lock:
            generator = None
            seed = req.get("seed")
            repetition_penalty = float(req.get("repetition_penalty", 1.0) or 1.0)
            presence_penalty = float(req.get("presence_penalty", 0.0) or 0.0)
            frequency_penalty = float(req.get("frequency_penalty", 0.0) or 0.0)

            t_start = time.perf_counter()
            ttft_ms: float | None = None

            reuse = bool(self.prefix_cache)
            sg_kwargs: dict = {}
            if hasattr(self.decoder, "last_cached_tokens"):
                sg_kwargs["reuse_prefix"] = reuse
            if seed is not None:
                sg_kwargs["seed"] = seed
            if repetition_penalty != 1.0:
                sg_kwargs["repetition_penalty"] = repetition_penalty
            if presence_penalty != 0.0:
                sg_kwargs["presence_penalty"] = presence_penalty
            if frequency_penalty != 0.0:
                sg_kwargs["frequency_penalty"] = frequency_penalty
            if want_logprobs:
                sg_kwargs["return_logprobs"] = True
                sg_kwargs["top_logprobs"] = top_logprobs

            raw_rf = req.get("raw_response_format")
            rf_lps = None
            if raw_rf is not None and raw_rf.get("type", "text") != "text":
                import w4a16_triton as _w4_rf
                _rf_proc = _w4_rf.build_logits_processor_from_response_format(
                    raw_rf,
                    self.tokenizer,
                    eos_token_ids=self.eos_token_ids or None,
                )
                if _rf_proc is not None:
                    rf_lps = [_rf_proc]
                    sg_kwargs["logits_processors"] = rf_lps

            lora_id_req = self.resolve_request_lora_id(req)
            use_spec = (
                self.speculative_ngram
                and self.max_batch_size == 1
                and lora_id_req is None
                and not want_logprobs
                and not rf_lps
                and repetition_penalty == 1.0
                and presence_penalty == 0.0
                and frequency_penalty == 0.0
                and getattr(self.decoder, "model", None) is not None
            )
            if use_spec:
                import w4a16_triton as _w4
                if self._spec_decoder is None:
                    self._spec_decoder = _w4.SpeculativeDecoder(
                        self.decoder.model,
                        max_cache_len=int(self.decoder.max_cache_len),
                        num_draft_tokens=self.speculative_k,
                        kv_cache_dtype=getattr(self.decoder, "kv_cache_dtype", "fp16"),
                        kv_quant_mode=getattr(self.decoder, "kv_quant_mode", "asymmetric"),
                        kv_group_size=getattr(self.decoder, "kv_group_size", None),
                    )
                token_iter = (
                    torch.tensor([[tok_i]], dtype=torch.long)
                    for tok_i in self._spec_decoder.stream(
                        input_ids,
                        max_new_tokens=max_new,
                        do_sample=do_sample,
                        temperature=float(req["temperature"]) if do_sample else 1.0,
                        top_k=int(req["top_k"]),
                        top_p=float(req["top_p"]),
                        eos_token_id=self.eos_token_ids or None,
                        seed=seed,
                    )
                )
            else:
                token_iter = self.decoder.stream_generate(
                    input_ids,
                    max_new_tokens=max_new,
                    do_sample=do_sample,
                    temperature=float(req["temperature"]),
                    top_k=int(req["top_k"]),
                    top_p=float(req["top_p"]),
                    eos_token_id=self.eos_token_ids or None,
                    generator=generator,
                    **sg_kwargs,
                )

            if lora_id_req is not None and self._lora_manager is not None:
                _orig_iter = token_iter
                def _lora_wrapped_iter(_it=_orig_iter, _lm=self._lora_manager, _lid=lora_id_req):
                    with _lm.active([_lid]):
                        yield from _it
                token_iter = _lora_wrapped_iter()

            for step_out in token_iter:
                if cancel_event.is_set():
                    finish_reason = "cancelled"
                    with self._metrics_lock:
                        self._cancelled_requests_total += 1
                    break
                if self.request_timeout_s > 0.0 and (time.perf_counter() - t_start) >= self.request_timeout_s:
                    with self._metrics_lock:
                        self._cancelled_requests_total += 1
                    raise TimeoutError(f"Request exceeded timeout of {self.request_timeout_s}s")
                if want_logprobs and isinstance(step_out, tuple):
                    tok_tensor, lp_info = step_out
                else:
                    tok_tensor, lp_info = step_out, None
                tok_id = int(tok_tensor[0, 0].item())
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t_start) * 1000.0

                if tok_id in eos_set:
                    finish_reason = "stop"
                    break

                generated_ids.append(tok_id)
                cur_lp_entry = None
                if want_logprobs and lp_info is not None:
                    cur_lp_entry = _build_token_logprob_entry(
                        self.tokenizer,
                        tok_id,
                        lp_info["token_logprobs"][0],
                        lp_info["top_logprobs"][0],
                    )
                    logprob_entries.append(cur_lp_entry)

                decoded = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
                # Hold back incomplete trailing UTF-8 replacement characters until completed.
                if decoded.endswith("\ufffd"):
                    continue
                if len(decoded) > len(emitted_text):
                    delta = decoded[len(emitted_text):]
                    emitted_text = decoded
                    safe = stop_filter.push(delta)
                    if safe:
                        if buffered:
                            buffered_parts.append(safe)
                        else:
                            ev_d = {"type": "delta", "text": safe}
                            if cur_lp_entry is not None:
                                ev_d["logprob_entry"] = cur_lp_entry
                            yield ev_d
                    if stop_filter.stopped:
                        finish_reason = "stop"
                        break
                    if json_mode and _has_balanced_json_object("".join(buffered_parts)):
                        finish_reason = "stop"
                        break

            cached_tokens = int(getattr(self.decoder, "last_cached_tokens", 0) or 0) if reuse else 0

            # Flush any remaining text if loop ended while holding back a partial char or stop tail.
            if generated_ids and not stop_filter.stopped:
                final_decoded = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
                if len(final_decoded) > len(emitted_text):
                    safe = stop_filter.push(final_decoded[len(emitted_text):])
                    if safe:
                        if buffered:
                            buffered_parts.append(safe)
                        else:
                            yield {"type": "delta", "text": safe}
                    if stop_filter.stopped:
                        finish_reason = "stop"
                tail = stop_filter.flush()
                if tail:
                    if buffered:
                        buffered_parts.append(tail)
                    else:
                        yield {"type": "delta", "text": tail}

            tool_calls: list[dict] = []
            if buffered:
                full_text = "".join(buffered_parts)
                if tools_active:
                    tool_calls, content = parse_tool_calls(full_text)
                    if tool_calls:
                        finish_reason = "tool_calls"
                        if content:
                            yield {"type": "delta", "text": content}
                        yield {"type": "tool_calls", "tool_calls": tool_calls}
                    elif full_text:
                        yield {"type": "delta", "text": full_text}
                elif full_text:
                    cleaned, _valid = extract_json_object(full_text)
                    yield {"type": "delta", "text": cleaned}

            total_s = time.perf_counter() - t_start
            total_ms = total_s * 1000.0
            n_comp = len(generated_ids)
            tok_per_s = (n_comp / total_s) if total_s > 0 else 0.0
        finally:
            with self._metrics_lock:
                self._active_requests = max(0, self._active_requests - 1)
                self._batches_total += 1
                self._batch_size_sum += 1

        self.record_request(
            streaming=bool(req.get("stream", False)),
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=n_comp,
            ttft_ms=ttft_ms if ttft_ms is not None else total_ms,
            total_ms=total_ms,
        )

        yield {
            "type": "done",
            "finish_reason": finish_reason,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": n_comp,
            "cached_tokens": cached_tokens,
            "ttft_ms": ttft_ms if ttft_ms is not None else total_ms,
            "total_ms": total_ms,
            "tok_per_s": tok_per_s,
            "tool_calls": tool_calls,
            "logprobs_entries": logprob_entries,
        }

    def _batcher_loop(self) -> None:
        """Background micro-batcher collecting up to max_batch_size concurrent requests."""
        while True:
            batch: list[_BatchRequest] = []
            with self._queue_cond:
                while not self._pending and not self._stop_batcher:
                    self._queue_cond.wait()
                if self._stop_batcher and not self._pending:
                    return
                if len(self._pending) < self.max_batch_size and self.batch_wait_ms > 0.0:
                    deadline = time.perf_counter() + self.batch_wait_ms / 1000.0
                    while len(self._pending) < self.max_batch_size and not self._stop_batcher:
                        remaining = deadline - time.perf_counter()
                        if remaining <= 0.0:
                            break
                        self._queue_cond.wait(timeout=remaining)
                if not self._pending:
                    continue
                # Isolate seeded requests onto single-item deterministic batches.
                first = self._pending.popleft()
                batch.append(first)
                if first.req.get("seed") is None:
                    while self._pending and len(batch) < self.max_batch_size:
                        if self._pending[0].req.get("seed") is not None:
                            break
                        batch.append(self._pending.popleft())
            self._run_batch(batch)

    def _finalize_batch_slot(
        self,
        item: _BatchRequest,
        *,
        generated_ids: list[int],
        finish_reason: str,
        buffered_parts: list[str],
        ttft_ms: float | None,
        t_start: float,
        logprobs_entries: list[dict] | None = None,
    ) -> None:
        tail = item.stop_filter.flush()
        if tail:
            if item.buffered:
                buffered_parts.append(tail)
            else:
                item.out_queue.put({"type": "delta", "text": tail})

        tool_calls = None
        if item.buffered:
            full_text = "".join(buffered_parts)
            if item.tools_active:
                tool_calls = parse_tool_calls(full_text)
                if tool_calls:
                    finish_reason = "tool_calls"
                    item.out_queue.put({"type": "tool_calls", "tool_calls": tool_calls})
                elif full_text:
                    item.out_queue.put({"type": "delta", "text": full_text})
            elif full_text:
                cleaned, _valid = extract_json_object(full_text)
                item.out_queue.put({"type": "delta", "text": cleaned})

        total_s = time.perf_counter() - t_start
        total_ms = total_s * 1000.0
        n_comp = len(generated_ids)
        tok_per_s = (n_comp / total_s) if total_s > 0 else 0.0
        eff_ttft = ttft_ms if ttft_ms is not None else total_ms

        self.record_request(
            streaming=bool(item.req.get("stream", False)),
            prompt_tokens=len(item.input_ids),
            cached_tokens=0,
            completion_tokens=n_comp,
            ttft_ms=eff_ttft,
            total_ms=total_ms,
        )
        item.out_queue.put(
            {
                "type": "done",
                "finish_reason": finish_reason,
                "prompt_tokens": len(item.input_ids),
                "completion_tokens": n_comp,
                "cached_tokens": 0,
                "ttft_ms": eff_ttft,
                "total_ms": total_ms,
                "tok_per_s": tok_per_s,
                "tool_calls": tool_calls,
                "logprobs_entries": logprobs_entries,
            }
        )

    def _pop_refill_candidate(
        self,
        cur_pos: int,
        max_cache_len: int,
    ) -> _BatchRequest | None:
        """Pop the first queued non-seeded request that fits in the remaining batch KV cache."""
        now = time.perf_counter()
        with self._queue_cond:
            checked = 0
            n_pending = len(self._pending)
            while checked < n_pending and self._pending:
                cand = self._pending[0]
                if cand.cancel_event.is_set():
                    self._pending.popleft()
                    with self._metrics_lock:
                        self._cancelled_requests_total += 1
                    self._finalize_batch_slot(
                        cand,
                        generated_ids=[],
                        finish_reason="cancelled",
                        buffered_parts=[],
                        ttft_ms=0.0,
                        t_start=cand.enqueued_at,
                    )
                    n_pending -= 1
                    continue
                if self.request_timeout_s > 0.0 and (now - cand.enqueued_at) >= self.request_timeout_s:
                    self._pending.popleft()
                    with self._metrics_lock:
                        self._cancelled_requests_total += 1
                    cand.out_queue.put(
                        {
                            "type": "error",
                            "error": TimeoutError(f"Request exceeded timeout of {self.request_timeout_s}s"),
                        }
                    )
                    n_pending -= 1
                    continue
                if cand.req.get("seed") is not None:
                    break
                prompt_len = len(cand.input_ids)
                if prompt_len < max_cache_len and (max(cur_pos, prompt_len) + max(1, cand.max_new) <= max_cache_len):
                    return self._pending.popleft()
                self._pending.rotate(-1)
                checked += 1
            if checked > 0:
                self._pending.rotate(checked)
        return None

    def _run_batch(self, batch: list[_BatchRequest]) -> None:
        import torch
        import w4a16_triton as w4

        k = len(batch)
        B = int(getattr(self.decoder, "batch_size", self.max_batch_size))
        if B < k:
            B = k
        dev = getattr(self.decoder, "device", torch.device("cpu"))
        if not isinstance(dev, torch.device):
            dev = torch.device(dev)

        eos_set = set(self.eos_token_ids)
        pad_id = getattr(self.tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = self.eos_token_ids[0] if self.eos_token_ids else 0
        pad_id = int(pad_id)

        slots: list[_BatchRequest | None] = [None] * B
        generated_ids: list[list[int]] = [[] for _ in range(B)]
        emitted_text: list[str] = [""] * B
        buffered_parts: list[list[str]] = [[] for _ in range(B)]
        finish_reason: list[str] = ["length"] * B
        ttft_ms: list[float | None] = [None] * B
        logprob_entries: list[list[dict] | None] = [None] * B
        generators: list[object] = [None] * B

        def _init_slot(idx: int, item: _BatchRequest) -> None:
            slots[idx] = item
            generated_ids[idx] = []
            emitted_text[idx] = ""
            buffered_parts[idx] = []
            finish_reason[idx] = "length"
            ttft_ms[idx] = None
            logprob_entries[idx] = [] if bool(item.req.get("logprobs", False)) else None
            generators[idx] = w4.make_sampling_generator(item.req.get("seed"), dev)

        for i, item in enumerate(batch):
            _init_slot(i, item)

        active_tracked = k
        with self._metrics_lock:
            self._active_requests += k
            self._batches_total += 1
            self._batch_size_sum += k

        deterministic = k == 1 and batch[0].req.get("seed") is not None
        can_refill = (
            self.continuous_batching
            and not deterministic
            and B > 1
            and hasattr(self.decoder, "prefill_slot")
        )
        prev_force = getattr(w4, "_FORCE_GEMV_SPLIT_K1", False)
        try:
            with self._lock:
                if deterministic:
                    w4._FORCE_GEMV_SPLIT_K1 = True

                any_initial_work = False
                for i in range(B):
                    item = slots[i]
                    if item is None:
                        continue
                    if item.cancel_event.is_set():
                        with self._metrics_lock:
                            self._cancelled_requests_total += 1
                        self._finalize_batch_slot(
                            item,
                            generated_ids=[],
                            finish_reason="cancelled",
                            buffered_parts=[],
                            ttft_ms=0.0,
                            t_start=item.enqueued_at,
                        )
                        slots[i] = None
                    elif item.max_new <= 0:
                        self._finalize_batch_slot(
                            item,
                            generated_ids=[],
                            finish_reason="length",
                            buffered_parts=[],
                            ttft_ms=0.0,
                            t_start=item.enqueued_at,
                        )
                        slots[i] = None
                    else:
                        any_initial_work = True

                if not any_initial_work:
                    return

                init_items = [s for s in slots if s is not None]
                for i in range(B):
                    slots[i] = None
                for i, item in enumerate(init_items):
                    _init_slot(i, item)
                k_init = len(init_items)

                P = max(len(item.input_ids) for item in init_items)
                padded = torch.full((B, P), pad_id, dtype=torch.long, device=dev)
                pad_lens = [P] * B
                for i, item in enumerate(init_items):
                    L = len(item.input_ids)
                    pl = P - L
                    pad_lens[i] = pl
                    padded[i, pl:] = torch.tensor(item.input_ids, dtype=torch.long, device=dev)

                prefill_sig = inspect.signature(self.decoder.prefill)
                if "pad_lens" in prefill_sig.parameters:
                    logits = self.decoder.prefill(
                        padded, reuse_prefix=False, pad_lens=pad_lens, active_slots=k_init
                    )
                else:
                    logits = self.decoder.prefill(padded)

                decode_fn = (
                    self.decoder._decode_one_eager
                    if (deterministic and hasattr(self.decoder, "_decode_one_eager"))
                    else self.decoder.decode_one
                )
                max_cache_len = int(getattr(self.decoder, "max_cache_len", 10**9))
                next_tok = torch.full((B, 1), pad_id, dtype=torch.long, device=dev)

                def _release_slot(idx: int) -> None:
                    slots[idx] = None
                    next_tok[idx, 0] = pad_id
                    if hasattr(self.decoder, "deactivate_slot"):
                        self.decoder.deactivate_slot(idx)

                def _process_slot(idx: int, slot_logits_1_1_v: torch.Tensor, now_ts: float) -> None:
                    item = slots[idx]
                    if item is None:
                        return
                    if item.cancel_event.is_set():
                        with self._metrics_lock:
                            self._cancelled_requests_total += 1
                        self._finalize_batch_slot(
                            item,
                            generated_ids=generated_ids[idx],
                            finish_reason="cancelled",
                            buffered_parts=buffered_parts[idx],
                            ttft_ms=ttft_ms[idx],
                            t_start=item.enqueued_at,
                            logprobs_entries=logprob_entries[idx],
                        )
                        _release_slot(idx)
                        return
                    if self.request_timeout_s > 0.0 and (now_ts - item.enqueued_at) >= self.request_timeout_s:
                        with self._metrics_lock:
                            self._cancelled_requests_total += 1
                        item.out_queue.put(
                            {
                                "type": "error",
                                "error": TimeoutError(f"Request exceeded timeout of {self.request_timeout_s}s"),
                            }
                        )
                        _release_slot(idx)
                        return

                    req = item.req
                    rep_pen = float(req.get("repetition_penalty", 1.0) or 1.0)
                    pres_pen = float(req.get("presence_penalty", 0.0) or 0.0)
                    freq_pen = float(req.get("frequency_penalty", 0.0) or 0.0)
                    want_lp = bool(req.get("logprobs", False))
                    top_lp = int(req.get("top_logprobs", 0) or 0)
                    seen = (item.input_ids + generated_ids[idx]) if rep_pen != 1.0 else None
                    gen_for_pen = generated_ids[idx] if (pres_pen != 0.0 or freq_pen != 0.0) else None
                    sampled = w4.sample_next_token(
                        slot_logits_1_1_v[:, -1, :],
                        do_sample=float(req["temperature"]) > 0.0,
                        temperature=float(req["temperature"]),
                        top_k=int(req["top_k"]),
                        top_p=float(req["top_p"]),
                        generator=generators[idx],
                        repetition_penalty=rep_pen,
                        seen_token_ids=seen,
                        presence_penalty=pres_pen,
                        frequency_penalty=freq_pen,
                        generated_token_ids=gen_for_pen,
                        return_logprobs=want_lp,
                        top_logprobs=top_lp,
                    )
                    if want_lp:
                        tok_t, lp_info = sampled
                    else:
                        tok_t, lp_info = sampled, None
                    tok_id = int(tok_t[0, 0].item())
                    if ttft_ms[idx] is None:
                        ttft_ms[idx] = (now_ts - item.enqueued_at) * 1000.0
                    if tok_id in eos_set:
                        finish_reason[idx] = "stop"
                        self._finalize_batch_slot(
                            item,
                            generated_ids=generated_ids[idx],
                            finish_reason=finish_reason[idx],
                            buffered_parts=buffered_parts[idx],
                            ttft_ms=ttft_ms[idx],
                            t_start=item.enqueued_at,
                            logprobs_entries=logprob_entries[idx],
                        )
                        _release_slot(idx)
                        return

                    generated_ids[idx].append(tok_id)
                    next_tok[idx, 0] = tok_id
                    cur_lp_entry = None
                    if want_lp and lp_info is not None:
                        cur_lp_entry = _build_token_logprob_entry(
                            self.tokenizer,
                            tok_id,
                            lp_info["token_logprobs"][0],
                            lp_info["top_logprobs"][0],
                        )
                        logprob_entries[idx].append(cur_lp_entry)

                    decoded = self.tokenizer.decode(generated_ids[idx], skip_special_tokens=True)
                    delta = decoded[len(emitted_text[idx]) :] if decoded.startswith(emitted_text[idx]) else decoded
                    emitted_text[idx] = decoded
                    if delta:
                        safe_delta = item.stop_filter.push(delta)
                        if safe_delta:
                            if item.buffered:
                                buffered_parts[idx].append(safe_delta)
                            else:
                                ev_d = {"type": "delta", "text": safe_delta}
                                if cur_lp_entry is not None:
                                    ev_d["logprob_entry"] = cur_lp_entry
                                item.out_queue.put(ev_d)

                    slot_done = False
                    if item.stop_filter.stopped:
                        finish_reason[idx] = "stop"
                        slot_done = True
                    elif item.json_mode and _has_balanced_json_object("".join(buffered_parts[idx])):
                        finish_reason[idx] = "stop"
                        slot_done = True
                    elif len(generated_ids[idx]) >= item.max_new:
                        finish_reason[idx] = "length"
                        slot_done = True

                    if slot_done:
                        self._finalize_batch_slot(
                            item,
                            generated_ids=generated_ids[idx],
                            finish_reason=finish_reason[idx],
                            buffered_parts=buffered_parts[idx],
                            ttft_ms=ttft_ms[idx],
                            t_start=item.enqueued_at,
                            logprobs_entries=logprob_entries[idx],
                        )
                        _release_slot(idx)

                def _try_refill_empty_slots() -> None:
                    nonlocal active_tracked
                    if not can_refill:
                        return
                    for idx in range(B):
                        if slots[idx] is not None:
                            continue
                        cur_pos = int(getattr(self.decoder, "_pos", 0))
                        if cur_pos >= max_cache_len - 1:
                            break
                        cand = self._pop_refill_candidate(cur_pos, max_cache_len)
                        if cand is None:
                            break
                        with self._metrics_lock:
                            self._slot_refills_total += 1
                            self._active_requests += 1
                            self._batch_size_sum += 1
                        active_tracked += 1
                        _init_slot(idx, cand)
                        cand_ids = torch.tensor([cand.input_ids], dtype=torch.long, device=dev)
                        slot_logits = self.decoder.prefill_slot(idx, cand_ids)
                        _process_slot(idx, slot_logits, time.perf_counter())

                # Step 0: process initial prefill logits
                now0 = time.perf_counter()
                for i in range(k_init):
                    _process_slot(i, logits[i : i + 1, -1:, :], now0)
                _try_refill_empty_slots()

                # Autoregressive continuous-batching decode loop
                while any(s is not None for s in slots):
                    if int(getattr(self.decoder, "_pos", 0)) >= max_cache_len:
                        break
                    logits = decode_fn(next_tok)
                    next_tok.fill_(pad_id)
                    now = time.perf_counter()
                    for i in range(B):
                        if slots[i] is not None:
                            _process_slot(i, logits[i : i + 1, -1:, :], now)
                    _try_refill_empty_slots()

                # Finalize any slots remaining if max_cache_len was reached
                for i in range(B):
                    item = slots[i]
                    if item is not None:
                        self._finalize_batch_slot(
                            item,
                            generated_ids=generated_ids[i],
                            finish_reason=finish_reason[i],
                            buffered_parts=buffered_parts[i],
                            ttft_ms=ttft_ms[i],
                            t_start=item.enqueued_at,
                            logprobs_entries=logprob_entries[i],
                        )
                        _release_slot(i)
        except Exception as exc:
            for i in range(B):
                item = slots[i]
                if item is not None:
                    item.out_queue.put({"type": "error", "error": exc})
                    slots[i] = None
        finally:
            if deterministic:
                w4._FORCE_GEMV_SPLIT_K1 = prev_force
            with self._metrics_lock:
                self._active_requests = max(0, self._active_requests - active_tracked)

    def record_request(
        self,
        *,
        streaming: bool,
        prompt_tokens: int,
        cached_tokens: int,
        completion_tokens: int,
        ttft_ms: float,
        total_ms: float,
    ) -> None:
        """Accumulate one completed generation into the /metrics counters."""
        decode_ms = max(float(total_ms) - float(ttft_ms), 0.0)
        decode_tokens = max(int(completion_tokens) - 1, 0)
        with self._metrics_lock:
            self._requests_total += 1
            if streaming:
                self._requests_streaming += 1
            self._prompt_tokens_total += int(prompt_tokens)
            self._cached_tokens_total += int(cached_tokens)
            if int(cached_tokens) > 0:
                self._prefix_cache_hits_total += 1
            else:
                self._prefix_cache_misses_total += 1
            self._completion_tokens_total += int(completion_tokens)
            self._ttft_ms_sum += float(ttft_ms)
            if decode_tokens > 0 and decode_ms > 0.0:
                self._decode_seconds_sum += decode_ms / 1000.0
                self._decode_tokens_total += decode_tokens

    def metrics_info(self) -> dict:
        """JSON telemetry for GET /metrics."""
        with self._metrics_lock:
            requests = self._requests_total
            prompt_total = self._prompt_tokens_total
            cached_total = self._cached_tokens_total
            hit_rate = (cached_total / prompt_total) if prompt_total > 0 else 0.0
            avg_ttft = (self._ttft_ms_sum / requests) if requests > 0 else 0.0
            avg_decode = (
                self._decode_tokens_total / self._decode_seconds_sum
                if self._decode_seconds_sum > 0.0
                else 0.0
            )
            return {
                "uptime_s": round(time.perf_counter() - self._started_monotonic, 3),
                "requests_total": requests,
                "requests_streaming": self._requests_streaming,
                "prompt_tokens_total": prompt_total,
                "cached_tokens_total": cached_total,
                "prefix_cache_hit_rate": round(hit_rate, 6),
                "completion_tokens_total": self._completion_tokens_total,
                "avg_ttft_ms": round(avg_ttft, 3),
                "avg_decode_tok_s": round(avg_decode, 3),
                "dtype": self.dtype,
                "kv_cache_dtype": getattr(self.decoder, "kv_cache_dtype", "fp16"),
                "prefill_chunk_size": getattr(self.decoder, "prefill_chunk_size", None),
                "loaded_from_checkpoint": bool(self.loaded_from_checkpoint),
                "checkpoint_format": self.checkpoint_format,
                "max_batch_size": self.max_batch_size,
                "batches_total": self._batches_total,
                "avg_batch_size": round(
                    (self._batch_size_sum / self._batches_total) if self._batches_total > 0 else 0.0,
                    3,
                ),
                "active_requests": self._active_requests,
                "prefix_cache_hits_total": self._prefix_cache_hits_total,
                "prefix_cache_misses_total": self._prefix_cache_misses_total,
                "slot_refills_total": self._slot_refills_total,
                "cancelled_requests_total": self._cancelled_requests_total,
                "continuous_batching": bool(self.paged_continuous_batching or self.continuous_batching),
                "paged_continuous_batching": self.paged_continuous_batching,
                "lora_adapters": self._lora_manager.list_adapters() if self._lora_manager is not None else [],
                "lora_memory_mib": (
                    round(self._lora_manager.total_memory_bytes() / (1024 * 1024), 4)
                    if self._lora_manager is not None
                    else 0.0
                ),
                "model": self.model_name,
                **(
                    {
                        "waiting_requests": cb_st.waiting_requests,
                        "kv_blocks_used": cb_st.kv_blocks_used,
                        "kv_blocks_cached": cb_st.kv_blocks_cached,
                        "kv_blocks_free": cb_st.kv_blocks_free,
                        "kv_blocks_total": cb_st.kv_blocks_total,
                        "cb_active_requests": cb_st.active_requests,
                        "cb_prefix_cache_hit_rate": cb_st.prefix_cache_hit_rate,
                        "cuda_graph_enabled": cb_st.cuda_graph_enabled,
                        "cuda_graph_buckets": list(cb_st.cuda_graph_buckets),
                        "cuda_graph_decode_steps": cb_st.cuda_graph_decode_steps,
                        "eager_decode_steps": cb_st.eager_decode_steps,
                    }
                    if (cb_st := (self._cb_engine.stats() if self._cb_engine is not None else None)) is not None
                    else {}
                ),
            }

    def prometheus_metrics(self) -> str:
        """Prometheus text exposition format (version 0.0.4) for GET /metrics/prometheus."""
        def _esc(val: str) -> str:
            return str(val).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")

        gpu_bytes = 0
        try:
            import torch
            dev = getattr(self.decoder, "device", None)
            if torch.cuda.is_available() and dev is not None and str(dev).startswith("cuda"):
                gpu_bytes = int(torch.cuda.memory_allocated(dev))
        except Exception:
            gpu_bytes = 0

        try:
            import w4a16_triton as w4
            version = str(getattr(w4, "__version__", "1.7.0"))
        except Exception:
            version = "1.7.0"

        with self._metrics_lock:
            reqs = self._requests_total
            p_toks = self._prompt_tokens_total
            c_toks = self._completion_tokens_total
            active = self._active_requests
            batches = self._batches_total
            avg_bs = (self._batch_size_sum / batches) if batches > 0 else 0.0
            hits = self._prefix_cache_hits_total
            misses = self._prefix_cache_misses_total
            refills = self._slot_refills_total
            cancelled = self._cancelled_requests_total

        kv_dtype = str(getattr(self.decoder, "kv_cache_dtype", "fp16"))
        lines = [
            "# HELP w4a16_requests_total Total completed inference requests.",
            "# TYPE w4a16_requests_total counter",
            f"w4a16_requests_total {reqs}",
            "# HELP w4a16_prompt_tokens_total Total prompt tokens processed.",
            "# TYPE w4a16_prompt_tokens_total counter",
            f"w4a16_prompt_tokens_total {p_toks}",
            "# HELP w4a16_completion_tokens_total Total completion tokens generated.",
            "# TYPE w4a16_completion_tokens_total counter",
            f"w4a16_completion_tokens_total {c_toks}",
            "# HELP w4a16_active_requests Current number of in-flight requests.",
            "# TYPE w4a16_active_requests gauge",
            f"w4a16_active_requests {active}",
            "# HELP w4a16_batches_total Total executed micro-batches.",
            "# TYPE w4a16_batches_total counter",
            f"w4a16_batches_total {batches}",
            "# HELP w4a16_batch_size_avg Average requests per executed micro-batch.",
            "# TYPE w4a16_batch_size_avg gauge",
            f"w4a16_batch_size_avg {avg_bs:.6f}",
            "# HELP w4a16_prefix_cache_hits_total Requests that reused at least one cached prefix token.",
            "# TYPE w4a16_prefix_cache_hits_total counter",
            f"w4a16_prefix_cache_hits_total {hits}",
            "# HELP w4a16_prefix_cache_misses_total Requests with zero cached prefix tokens.",
            "# TYPE w4a16_prefix_cache_misses_total counter",
            f"w4a16_prefix_cache_misses_total {misses}",
            "# HELP w4a16_slot_refills_total Total dynamic slot refills performed during continuous batching.",
            "# TYPE w4a16_slot_refills_total counter",
            f"w4a16_slot_refills_total {refills}",
            "# HELP w4a16_cancelled_requests_total Total requests cancelled due to client disconnect or timeout.",
            "# TYPE w4a16_cancelled_requests_total counter",
            f"w4a16_cancelled_requests_total {cancelled}",
            "# HELP w4a16_gpu_memory_allocated_bytes Current CUDA memory allocated in bytes.",
            "# TYPE w4a16_gpu_memory_allocated_bytes gauge",
            f"w4a16_gpu_memory_allocated_bytes {gpu_bytes}",
            "# HELP w4a16_model_info Static metadata about the loaded W4A16 model.",
            "# TYPE w4a16_model_info gauge",
            (
                f'w4a16_model_info{{model="{_esc(self.model_name)}",'
                f'dtype="{_esc(self.dtype)}",'
                f'kv_cache_dtype="{_esc(kv_dtype)}",'
                f'version="{_esc(version)}"}} 1'
            ),
        ]
        return "\n".join(lines) + "\n"

    def _cb_worker_loop(self) -> None:
        """Background iteration-level continuous batching worker driving ContinuousBatchingEngine.step()."""
        import w4a16_triton as _w4

        while True:
            with self._cb_cond:
                while not self._cb_stop and not self._cb_pending and not self._cb_engine.has_unfinished_requests():
                    self._cb_cond.wait(timeout=0.05)
                if self._cb_stop:
                    # Drain pending items on shutdown
                    while self._cb_pending:
                        it = self._cb_pending.popleft()
                        it.out_queue.put({"type": "error", "error": RuntimeError("Server shutting down")})
                    for meta in list(self._cb_active_items.values()):
                        meta["item"].out_queue.put({"type": "error", "error": RuntimeError("Server shutting down")})
                    self._cb_active_items.clear()
                    return

                # Admit newly arrived requests into ContinuousBatchingEngine
                while self._cb_pending:
                    it = self._cb_pending.popleft()
                    if it.cancel_event.is_set():
                        with self._metrics_lock:
                            self._cancelled_requests_total += 1
                        self._finalize_batch_slot(
                            it,
                            generated_ids=[],
                            finish_reason="cancelled",
                            buffered_parts=[],
                            ttft_ms=0.0,
                            t_start=it.enqueued_at,
                        )
                        continue
                    req = it.req
                    try:
                        lora_id_req = self.resolve_request_lora_id(req)
                    except ValueError as exc:
                        it.out_queue.put({"type": "error", "error": exc})
                        continue
                    sp = _w4.SamplingParams(
                        max_new_tokens=it.max_new,
                        temperature=float(req.get("temperature", 0.0)),
                        top_p=float(req.get("top_p", 1.0)),
                        top_k=int(req.get("top_k", 0)),
                        repetition_penalty=float(req.get("repetition_penalty", 1.0)),
                        presence_penalty=float(req.get("presence_penalty", 0.0)),
                        frequency_penalty=float(req.get("frequency_penalty", 0.0)),
                        seed=req.get("seed"),
                        response_format=req.get("raw_response_format"),
                        lora_id=lora_id_req,
                    )
                    rid = self._cb_engine.add_request(it.input_ids, sampling_params=sp)
                    self._cb_active_items[rid] = {
                        "item": it,
                        "generated_ids": [],
                        "emitted_text": "",
                        "buffered_parts": [],
                        "ttft_ms": None,
                        "cached_tokens": 0,
                    }
                    with self._metrics_lock:
                        self._active_requests = len(self._cb_active_items)

                # Abort any cancelled or timed-out active requests immediately
                now = time.perf_counter()
                for rid in list(self._cb_active_items.keys()):
                    meta = self._cb_active_items[rid]
                    it = meta["item"]
                    if it.cancel_event.is_set():
                        self._cb_engine.abort_request(rid)
                        self._cb_active_items.pop(rid, None)
                        with self._metrics_lock:
                            self._cancelled_requests_total += 1
                            self._active_requests = len(self._cb_active_items)
                        self._finalize_batch_slot(
                            it,
                            generated_ids=meta["generated_ids"],
                            finish_reason="cancelled",
                            buffered_parts=meta["buffered_parts"],
                            ttft_ms=meta["ttft_ms"],
                            t_start=it.enqueued_at,
                        )
                    elif self.request_timeout_s > 0.0 and (now - it.enqueued_at) >= self.request_timeout_s:
                        self._cb_engine.abort_request(rid)
                        self._cb_active_items.pop(rid, None)
                        with self._metrics_lock:
                            self._cancelled_requests_total += 1
                            self._active_requests = len(self._cb_active_items)
                        it.out_queue.put(
                            {"type": "error", "error": TimeoutError(f"Request exceeded timeout of {self.request_timeout_s}s")}
                        )

                if not self._cb_engine.has_unfinished_requests():
                    continue

                try:
                    step_outs = self._cb_engine.step()
                except Exception as exc:
                    for rid, meta in list(self._cb_active_items.items()):
                        self._cb_engine.abort_request(rid)
                        meta["item"].out_queue.put({"type": "error", "error": exc})
                    self._cb_active_items.clear()
                    with self._metrics_lock:
                        self._active_requests = 0
                    continue

                if step_outs:
                    with self._metrics_lock:
                        self._batches_total += 1
                        self._batch_size_sum += len(step_outs)

                for so in step_outs:
                    meta = self._cb_active_items.get(so.request_id)
                    if meta is None:
                        continue
                    it = meta["item"]
                    meta["cached_tokens"] = so.cached_prompt_tokens
                    if meta["ttft_ms"] is None:
                        meta["ttft_ms"] = (time.perf_counter() - it.enqueued_at) * 1000.0

                    tok_id = so.token_id
                    stopped_by_filter = False
                    if tok_id is not None and not (so.finished and so.finish_reason == "stop" and tok_id in self.eos_token_ids):
                        meta["generated_ids"].append(tok_id)
                        decoded = self.tokenizer.decode(meta["generated_ids"], skip_special_tokens=True)
                        if not decoded.endswith("\ufffd") and len(decoded) > len(meta["emitted_text"]):
                            delta = decoded[len(meta["emitted_text"]):]
                            meta["emitted_text"] = decoded
                            safe = it.stop_filter.push(delta)
                            if safe:
                                if it.buffered:
                                    meta["buffered_parts"].append(safe)
                                else:
                                    it.out_queue.put({"type": "delta", "text": safe})
                            if it.stop_filter.stopped:
                                stopped_by_filter = True

                    if stopped_by_filter and not so.finished:
                        self._cb_engine.abort_request(so.request_id)
                        self._cb_active_items.pop(so.request_id, None)
                        with self._metrics_lock:
                            self._active_requests = len(self._cb_active_items)
                        total_s = time.perf_counter() - it.enqueued_at
                        self._finalize_cb_item(meta, finish_reason="stop", total_s=total_s)
                    elif so.finished:
                        self._cb_active_items.pop(so.request_id, None)
                        with self._metrics_lock:
                            self._active_requests = len(self._cb_active_items)
                        total_s = time.perf_counter() - it.enqueued_at
                        self._finalize_cb_item(meta, finish_reason=so.finish_reason or "length", total_s=total_s)

    def _finalize_cb_item(self, meta: dict, *, finish_reason: str, total_s: float) -> None:
        it = meta["item"]
        generated_ids = meta["generated_ids"]
        buffered_parts = meta["buffered_parts"]
        rem = it.stop_filter.flush()
        if rem:
            if it.buffered:
                buffered_parts.append(rem)
            else:
                it.out_queue.put({"type": "delta", "text": rem})

        tool_calls = None
        if it.buffered:
            full_text = "".join(buffered_parts)
            if it.tools_active:
                tool_calls, clean_text = parse_tool_calls(full_text)
                if tool_calls:
                    finish_reason = "tool_calls"
                    if clean_text:
                        it.out_queue.put({"type": "delta", "text": clean_text})
                elif full_text:
                    it.out_queue.put({"type": "delta", "text": full_text})
            elif it.json_mode:
                extracted, _ = extract_json_object(full_text)
                if extracted:
                    it.out_queue.put({"type": "delta", "text": extracted})
                elif full_text:
                    it.out_queue.put({"type": "delta", "text": full_text})

        total_ms = total_s * 1000.0
        n_comp = len(generated_ids)
        tok_per_s = (n_comp / total_s) if total_s > 0 else 0.0
        eff_ttft = meta["ttft_ms"] if meta["ttft_ms"] is not None else total_ms
        cached_toks = int(meta.get("cached_tokens", 0))
        self.record_request(
            streaming=bool(it.req.get("stream", False)),
            prompt_tokens=len(it.input_ids),
            cached_tokens=cached_toks,
            completion_tokens=n_comp,
            ttft_ms=eff_ttft,
            total_ms=total_ms,
        )
        it.out_queue.put(
            {
                "type": "done",
                "finish_reason": finish_reason,
                "prompt_tokens": len(it.input_ids),
                "completion_tokens": n_comp,
                "cached_tokens": cached_toks,
                "ttft_ms": eff_ttft,
                "total_ms": total_ms,
                "tok_per_s": tok_per_s,
                "tool_calls": tool_calls,
                "logprobs_entries": None,
            }
        )

    def close(self) -> None:
        self._closed = True
        if self._cb_thread is not None:
            with self._cb_cond:
                self._cb_stop = True
                self._cb_cond.notify_all()
            self._cb_thread.join(timeout=5.0)
            self._cb_thread = None
        if self._cb_engine is not None:
            try:
                self._cb_engine.close()
            except Exception:
                pass
            self._cb_engine = None
        if getattr(self, "_spec_decoder", None) is not None:
            try:
                self._spec_decoder.close()
            except Exception:
                pass
            self._spec_decoder = None
        if self._batcher_thread is not None:
            with self._queue_cond:
                self._stop_batcher = True
                self._queue_cond.notify_all()
            self._batcher_thread.join(timeout=5.0)
            self._batcher_thread = None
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
    api_key: str | None = None,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer serving OpenAI-compatible endpoints."""
    expected_api_key = str(api_key) if api_key else None

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            if not quiet:
                super().log_message(format, *args)

        def _send_json(self, status: int, body: dict, extra_headers: dict[str, str] | None = None) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Access-Control-Allow-Origin", "*")
            if extra_headers:
                for hk, hv in extra_headers.items():
                    self.send_header(hk, hv)
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def _send_error_json(
            self,
            status: int,
            message: str,
            err_type: str = "invalid_request_error",
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            self._send_json(status, {"error": {"message": message, "type": err_type}}, extra_headers=extra_headers)

        def _check_auth(self) -> bool:
            if not expected_api_key:
                return True
            auth = self.headers.get("Authorization", "")
            if not auth.startswith("Bearer "):
                self._send_error_json(
                    HTTPStatus.UNAUTHORIZED,
                    "Invalid or missing API key",
                    "authentication_error",
                    extra_headers={"WWW-Authenticate": "Bearer"},
                )
                return False
            provided = auth[7:].strip()
            if not hmac.compare_digest(provided, expected_api_key):
                self._send_error_json(
                    HTTPStatus.UNAUTHORIZED,
                    "Invalid or missing API key",
                    "authentication_error",
                    extra_headers={"WWW-Authenticate": "Bearer"},
                )
                return False
            return True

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
            if not self._check_auth():
                return
            if path == "/v1/models":
                self._send_json(HTTPStatus.OK, engine.models_info())
                return
            if path in ("/metrics", "/v1/metrics"):
                self._send_json(HTTPStatus.OK, engine.metrics_info())
                return
            if path == "/metrics/prometheus":
                raw = engine.prometheus_metrics().encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)
                return
            self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown endpoint: {path}", "not_found")

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if not self._check_auth():
                return
            if path in ("/v1/lora/load", "/v1/lora/unload"):
                try:
                    clen = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    self._send_error_json(HTTPStatus.BAD_REQUEST, "Invalid Content-Length header")
                    return
                raw = self.rfile.read(clen) if clen > 0 else b""
                try:
                    body = json.loads(raw.decode("utf-8"))
                except Exception as exc:
                    self._send_error_json(HTTPStatus.BAD_REQUEST, f"Invalid JSON body: {exc}")
                    return
                if not isinstance(body, dict):
                    self._send_error_json(HTTPStatus.BAD_REQUEST, "Request body must be a JSON object")
                    return
                if path == "/v1/lora/load":
                    name = body.get("name")
                    lpath = body.get("path")
                    try:
                        meta = engine.load_lora(name, lpath)
                    except (ValueError, ImportError, OSError) as exc:
                        self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
                        return
                    self._send_json(HTTPStatus.OK, meta)
                    return
                name = body.get("name")
                if not name or not str(name).strip():
                    self._send_error_json(HTTPStatus.BAD_REQUEST, "Missing required field 'name'")
                    return
                if not engine.unload_lora(str(name).strip()):
                    self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown LoRA adapter: {name!r}", "not_found")
                    return
                self._send_json(HTTPStatus.OK, {"status": "unloaded", "name": str(name).strip()})
                return
            if path not in ("/v1/chat/completions", "/v1/completions"):
                self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown endpoint: {path}", "not_found")
                return
            is_completion = path == "/v1/completions"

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
                if is_completion:
                    req = parse_completion_request(payload, default_model=engine.model_name)
                else:
                    req = parse_chat_completion_request(payload, default_model=engine.model_name)
                engine.resolve_request_lora_id(req)
            except ValueError as exc:
                self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
                return

            completion_id = f"{'cmpl' if is_completion else 'chatcmpl'}-{uuid.uuid4().hex[:24]}"
            created = int(time.time())
            model_id = req["model"]
            n_choices = int(req.get("n", 1) or 1)

            def _sub_req(idx: int) -> dict:
                if n_choices == 1:
                    return req
                sub = dict(req)
                sub["n"] = 1
                if sub.get("seed") is not None:
                    sub["seed"] = int(sub["seed"]) + idx
                return sub

            def _run_one_sync(idx: int) -> tuple[str, dict, list[dict]]:
                parts: list[str] = []
                done_ev: dict = {}
                tcalls: list[dict] = []
                for ev in engine.stream_chat(_sub_req(idx)):
                    if ev["type"] == "delta":
                        parts.append(ev["text"])
                    elif ev["type"] == "tool_calls":
                        tcalls = ev["tool_calls"]
                    elif ev["type"] == "done":
                        done_ev = ev
                return "".join(parts), done_ev, tcalls

            if not req["stream"]:
                try:
                    if n_choices == 1:
                        results = [_run_one_sync(0)]
                    else:
                        with ThreadPoolExecutor(max_workers=n_choices) as pool:
                            futs = [pool.submit(_run_one_sync, i) for i in range(n_choices)]
                            results = [f.result() for f in futs]
                except ValueError as exc:
                    self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
                    return
                except TimeoutError as exc:
                    self._send_error_json(HTTPStatus.GATEWAY_TIMEOUT, str(exc), "timeout_error")
                    return
                except Exception as exc:
                    self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc), "server_error")
                    return

                choices_out: list[dict] = []
                total_comp_tokens = 0
                for idx, (text_out, done_ev, tcalls) in enumerate(results):
                    total_comp_tokens += int(done_ev.get("completion_tokens", 0))
                    lp_payload = _format_logprobs_payload(
                        done_ev.get("logprobs_entries"),
                        completion=is_completion,
                    )
                    if is_completion:
                        choices_out.append(
                            {
                                "index": idx,
                                "text": text_out,
                                "logprobs": lp_payload,
                                "finish_reason": done_ev.get("finish_reason", "stop"),
                            }
                        )
                    else:
                        msg: dict = {"role": "assistant", "content": None if (tcalls and not text_out) else text_out}
                        if tcalls:
                            msg["tool_calls"] = tcalls
                        ch: dict = {
                            "index": idx,
                            "message": msg,
                            "finish_reason": done_ev.get("finish_reason", "stop"),
                        }
                        if lp_payload is not None:
                            ch["logprobs"] = lp_payload
                        choices_out.append(ch)

                first_done = results[0][1]
                resp = build_completion_response(
                    completion_id=completion_id,
                    created=created,
                    model=model_id,
                    prompt_tokens=first_done.get("prompt_tokens", 0),
                    completion_tokens=total_comp_tokens,
                    ttft_ms=first_done.get("ttft_ms"),
                    total_ms=first_done.get("total_ms"),
                    tok_per_s=first_done.get("tok_per_s"),
                    cached_tokens=first_done.get("cached_tokens", 0),
                    completion=is_completion,
                    choices=choices_out,
                )
                self._send_json(HTTPStatus.OK, resp)
                return

            # Streaming SSE response
            def _write_sse(frame: str) -> None:
                self.wfile.write(frame.encode("utf-8"))
                self.wfile.flush()

            if n_choices == 1:
                cancel_event = threading.Event()
                try:
                    event_iter = engine.stream_chat(req, cancel_event=cancel_event)
                    first_ev = next(event_iter)
                except ValueError as exc:
                    self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
                    return
                except TimeoutError as exc:
                    self._send_error_json(HTTPStatus.GATEWAY_TIMEOUT, str(exc), "timeout_error")
                    return
                except Exception as exc:
                    self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc), "server_error")
                    return

                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Accel-Buffering", "no")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Connection", "close")
                self.end_headers()

                try:
                    if not is_completion:
                        _write_sse(
                            format_sse_chunk(
                                completion_id=completion_id,
                                created=created,
                                model=model_id,
                                delta={"role": "assistant", "content": ""},
                            )
                        )

                    def _handle_event(ev: dict) -> None:
                        if ev.get("type") == "start":
                            return
                        if ev["type"] == "tool_calls":
                            deltas = [
                                {
                                    "index": i,
                                    "id": tc["id"],
                                    "type": "function",
                                    "function": {"name": tc["function"]["name"], "arguments": tc["function"]["arguments"]},
                                }
                                for i, tc in enumerate(ev["tool_calls"])
                            ]
                            _write_sse(
                                format_sse_chunk(
                                    completion_id=completion_id,
                                    created=created,
                                    model=model_id,
                                    delta={"tool_calls": deltas},
                                )
                            )
                        elif ev["type"] == "delta" and ev["text"]:
                            lp_chunk = (
                                _format_logprobs_payload([ev["logprob_entry"]], completion=is_completion)
                                if ev.get("logprob_entry") is not None
                                else None
                            )
                            _write_sse(
                                format_sse_chunk(
                                    completion_id=completion_id,
                                    created=created,
                                    model=model_id,
                                    delta={"content": ev["text"]},
                                    completion=is_completion,
                                    text=ev["text"],
                                    logprobs=lp_chunk,
                                )
                            )
                        elif ev["type"] == "done":
                            usage = {
                                "prompt_tokens": int(ev.get("prompt_tokens", 0)),
                                "completion_tokens": int(ev.get("completion_tokens", 0)),
                                "total_tokens": int(ev.get("prompt_tokens", 0)) + int(ev.get("completion_tokens", 0)),
                                "prompt_tokens_details": {"cached_tokens": int(ev.get("cached_tokens", 0))},
                            }
                            if req.get("include_usage"):
                                _write_sse(
                                    format_sse_chunk(
                                        completion_id=completion_id,
                                        created=created,
                                        model=model_id,
                                        delta={},
                                        finish_reason=ev.get("finish_reason", "stop"),
                                        usage=None,
                                        completion=is_completion,
                                        text="",
                                    )
                                )
                                _write_sse(
                                    format_sse_chunk(
                                        completion_id=completion_id,
                                        created=created,
                                        model=model_id,
                                        delta={},
                                        usage=usage,
                                        completion=is_completion,
                                        choices=[],
                                    )
                                )
                            else:
                                _write_sse(
                                    format_sse_chunk(
                                        completion_id=completion_id,
                                        created=created,
                                        model=model_id,
                                        delta={},
                                        finish_reason=ev.get("finish_reason", "stop"),
                                        usage=usage,
                                        completion=is_completion,
                                        text="",
                                    )
                                )

                    _handle_event(first_ev)
                    for ev in event_iter:
                        _handle_event(ev)
                    _write_sse(SSE_DONE)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    cancel_event.set()
                    try:
                        event_iter.close()
                    except Exception:
                        pass
                return

            # Streaming SSE with n > 1: fan out concurrently and multiplex deltas
            shared_q: queue.Queue = queue.Queue()
            cancel_events = [threading.Event() for _ in range(n_choices)]

            def _produce(idx: int) -> None:
                try:
                    for ev in engine.stream_chat(_sub_req(idx), cancel_event=cancel_events[idx]):
                        shared_q.put((idx, ev))
                except Exception as exc:
                    shared_q.put((idx, {"type": "error", "error": exc}))

            threads = [threading.Thread(target=_produce, args=(i,), daemon=True) for i in range(n_choices)]
            for t in threads:
                t.start()

            first_idx, first_ev = shared_q.get()
            if first_ev.get("type") == "error":
                for ce in cancel_events:
                    ce.set()
                err = first_ev["error"]
                if isinstance(err, ValueError):
                    self._send_error_json(HTTPStatus.BAD_REQUEST, str(err))
                elif isinstance(err, TimeoutError):
                    self._send_error_json(HTTPStatus.GATEWAY_TIMEOUT, str(err), "timeout_error")
                else:
                    self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, str(err), "server_error")
                return

            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Connection", "close")
            self.end_headers()

            done_count = 0
            prompt_tokens_n = 0
            cached_tokens_n = 0
            comp_tokens_sum = 0

            try:
                if not is_completion:
                    for idx in range(n_choices):
                        _write_sse(
                            format_sse_chunk(
                                completion_id=completion_id,
                                created=created,
                                model=model_id,
                                delta={"role": "assistant", "content": ""},
                                choice_index=idx,
                            )
                        )

                def _emit_multi(idx: int, ev: dict) -> None:
                    nonlocal done_count, prompt_tokens_n, cached_tokens_n, comp_tokens_sum
                    et = ev.get("type")
                    if et == "start":
                        return
                    if et == "delta" and ev.get("text"):
                        lp_chunk = (
                            _format_logprobs_payload([ev["logprob_entry"]], completion=is_completion)
                            if ev.get("logprob_entry") is not None
                            else None
                        )
                        _write_sse(
                            format_sse_chunk(
                                completion_id=completion_id,
                                created=created,
                                model=model_id,
                                delta={"content": ev["text"]},
                                completion=is_completion,
                                text=ev["text"],
                                logprobs=lp_chunk,
                                choice_index=idx,
                            )
                        )
                    elif et == "done":
                        done_count += 1
                        if idx == 0 or prompt_tokens_n == 0:
                            prompt_tokens_n = int(ev.get("prompt_tokens", 0))
                            cached_tokens_n = int(ev.get("cached_tokens", 0))
                        comp_tokens_sum += int(ev.get("completion_tokens", 0))
                        _write_sse(
                            format_sse_chunk(
                                completion_id=completion_id,
                                created=created,
                                model=model_id,
                                delta={},
                                finish_reason=ev.get("finish_reason", "stop"),
                                completion=is_completion,
                                text="",
                                choice_index=idx,
                            )
                        )
                    elif et == "error":
                        done_count += 1

                _emit_multi(first_idx, first_ev)
                while done_count < n_choices:
                    idx, ev = shared_q.get()
                    _emit_multi(idx, ev)

                if req.get("include_usage"):
                    usage = {
                        "prompt_tokens": prompt_tokens_n,
                        "completion_tokens": comp_tokens_sum,
                        "total_tokens": prompt_tokens_n + comp_tokens_sum,
                        "prompt_tokens_details": {"cached_tokens": cached_tokens_n},
                    }
                    _write_sse(
                        format_sse_chunk(
                            completion_id=completion_id,
                            created=created,
                            model=model_id,
                            delta={},
                            usage=usage,
                            completion=is_completion,
                            choices=[],
                        )
                    )
                _write_sse(SSE_DONE)
            except (BrokenPipeError, ConnectionResetError, OSError):
                for ce in cancel_events:
                    ce.set()

    return _ReuseThreadingHTTPServer((host, int(port)), Handler)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="w4a16-serve",
        description="Zero-dependency OpenAI-compatible local streaming server for w4a16-triton.",
    )
    p.add_argument("--model", default=None, help="Hugging Face model ID or local path (optional with --checkpoint if the checkpoint records its base model)")
    p.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    p.add_argument("--group-size", type=int, default=128, help="W4A16 weight group size (0 = FP16)")
    p.add_argument("--max-cache-len", type=int, default=2048, help="Static KV cache length")
    p.add_argument(
        "--kv-cache-dtype",
        choices=["fp16", "int8", "int4"],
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
    p.add_argument("--checkpoint", default=None, help="Pre-quantized W4A16/AWQ/GPTQ checkpoint directory or HuggingFace Hub repo ID to load directly onto the GPU")
    p.add_argument("--revision", default=None, help="Optional HuggingFace Hub revision (branch, tag, or commit) for --checkpoint")
    p.add_argument("--save-checkpoint", default=None, help="Quantize --model and save a serving checkpoint (weights, config.json, tokenizer) to this directory, then exit")
    p.add_argument("--device", default="cuda", help="Target device (default: cuda)")
    p.add_argument("--quiet", action="store_true", help="Suppress per-request access logs")
    p.add_argument(
        "--prefill-chunk-size",
        type=int,
        default=32,
        help="CUDA-Graph chunked prefill size for B=1 short suffixes (default: 32; 0 disables)",
    )
    p.add_argument(
        "--no-prefix-cache",
        action="store_true",
        help="Disable multi-turn prefix KV-cache reuse (enabled by default)",
    )
    p.add_argument(
        "--max-batch-size",
        type=int,
        default=1,
        help="Maximum concurrent requests per micro-batch (default: 1)",
    )
    p.add_argument(
        "--batch-wait-ms",
        type=float,
        default=10.0,
        help="Max ms to coalesce concurrent requests when --max-batch-size > 1 (default: 10.0)",
    )
    p.add_argument(
        "--no-continuous-batching",
        action="store_true",
        help="Disable iteration-level dynamic slot refill when --max-batch-size > 1",
    )
    p.add_argument(
        "--api-key",
        default=None,
        help="Require Authorization: Bearer <key> on /v1/* and /metrics* (or set W4A16_API_KEY env var)",
    )
    p.add_argument(
        "--request-timeout-s",
        type=float,
        default=0.0,
        help="Optional per-request timeout in seconds (0 = disabled)",
    )
    p.add_argument(
        "--fuse-all",
        action="store_true",
        help="Enable all CUDA-Graph-safe fusions (SwiGLU, QKV, RMSNorm, RoPE, Residual+RMSNorm, Flash-Decode)",
    )
    p.add_argument(
        "--speculative-ngram",
        action="store_true",
        help="Enable lossless zero-VRAM N-gram / prompt-lookup speculative decoding for single-request serving",
    )
    p.add_argument(
        "--speculative-k",
        type=int,
        default=5,
        help="Max draft tokens proposed per step when --speculative-ngram is enabled (default: 5)",
    )
    p.add_argument(
        "--continuous-batching",
        action="store_true",
        help="Enable iteration-level paged ContinuousBatchingEngine (auto-raises max-batch-size to 16 if unset)",
    )
    p.add_argument(
        "--prefix-caching",
        dest="prefix_caching",
        action="store_true",
        default=None,
        help="Enable automatic block-level CoW prefix caching (default: enabled)",
    )
    p.add_argument(
        "--no-prefix-caching",
        dest="prefix_caching",
        action="store_false",
        help="Disable automatic block-level CoW prefix caching",
    )
    p.add_argument(
        "--max-num-blocks",
        type=int,
        default=None,
        help="Optional physical KV block pool size for --continuous-batching (default: auto)",
    )
    p.add_argument(
        "--cb-cuda-graph",
        dest="cb_cuda_graph",
        action="store_true",
        default=True,
        help="Enable multi-bucket CUDA-Graph decode inside --continuous-batching on CUDA (default: enabled)",
    )
    p.add_argument(
        "--no-cb-cuda-graph",
        dest="cb_cuda_graph",
        action="store_false",
        help="Disable multi-bucket CUDA-Graph decode inside --continuous-batching (use eager paged decode)",
    )
    p.add_argument(
        "--cb-cuda-graph-buckets",
        default=None,
        help="Optional comma-separated CUDA-Graph batch buckets for --continuous-batching (e.g. 1,2,4,8,16)",
    )
    p.add_argument(
        "--lora",
        action="append",
        default=None,
        metavar="NAME=PATH",
        help="Load a PEFT LoRA adapter directory at startup (repeatable, e.g. --lora sql=/path/to/sql_lora)",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.save_checkpoint:
        if not args.model:
            raise SystemExit("--save-checkpoint requires --model")
        return _save_checkpoint_cli(args)
    if not args.model and not args.checkpoint:
        raise SystemExit("one of --model or --checkpoint is required")
    cb_buckets = (
        [int(x.strip()) for x in str(args.cb_cuda_graph_buckets).split(",") if x.strip()]
        if getattr(args, "cb_cuda_graph_buckets", None)
        else None
    )
    lora_map: dict[str, str] | None = None
    if getattr(args, "lora", None):
        lora_map = {}
        for spec in args.lora:
            if "=" not in spec:
                raise SystemExit(f"Invalid --lora argument {spec!r}; expected NAME=PATH")
            lname, lpath = spec.split("=", 1)
            lname, lpath = lname.strip(), lpath.strip()
            if not lname or not lpath:
                raise SystemExit(f"Invalid --lora argument {spec!r}; expected NAME=PATH")
            lora_map[lname] = lpath
    if args.checkpoint and not args.model:
        print(
            f"[w4a16-serve] loading checkpoint {args.checkpoint} "
            f"(kv={args.kv_cache_dtype}/{args.kv_quant_mode}, max_cache_len={args.max_cache_len})...",
            flush=True,
        )
        engine = W4A16ServerEngine.from_checkpoint(
            args.checkpoint,
            group_size=args.group_size,
            max_cache_len=args.max_cache_len,
            kv_cache_dtype=args.kv_cache_dtype,
            kv_quant_mode=args.kv_quant_mode,
            kv_group_size=args.kv_group_size,
            dtype=args.dtype,
            device=args.device,
            prefix_cache=(not args.no_prefix_cache) if args.prefix_caching is None else bool(args.prefix_caching),
            prefill_chunk_size=args.prefill_chunk_size,
            max_batch_size=(16 if (args.continuous_batching and args.max_batch_size == 1) else args.max_batch_size),
            batch_wait_ms=args.batch_wait_ms,
            revision=args.revision,
            continuous_batching=not args.no_continuous_batching,
            request_timeout_s=args.request_timeout_s,
            fuse_all=args.fuse_all,
            speculative_ngram=args.speculative_ngram,
            speculative_k=args.speculative_k,
            paged_continuous_batching=args.continuous_batching,
            max_num_blocks=args.max_num_blocks,
            cb_prefill_chunk_size=(256 if (args.continuous_batching and args.prefill_chunk_size == 32) else args.prefill_chunk_size),
            cb_cuda_graph=args.cb_cuda_graph,
            cb_cuda_graph_buckets=cb_buckets,
            lora_adapters=lora_map,
        )
        return _serve_engine(engine, args)
    if not args.model:
        raise SystemExit("--model is required")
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
        prefix_cache=(not args.no_prefix_cache) if args.prefix_caching is None else bool(args.prefix_caching),
        prefill_chunk_size=args.prefill_chunk_size,
        max_batch_size=(16 if (args.continuous_batching and args.max_batch_size == 1) else args.max_batch_size),
        batch_wait_ms=args.batch_wait_ms,
        continuous_batching=not args.no_continuous_batching,
        request_timeout_s=args.request_timeout_s,
        fuse_all=args.fuse_all,
        speculative_ngram=args.speculative_ngram,
        speculative_k=args.speculative_k,
        paged_continuous_batching=args.continuous_batching,
        max_num_blocks=args.max_num_blocks,
        cb_prefill_chunk_size=(256 if (args.continuous_batching and args.prefill_chunk_size == 32) else args.prefill_chunk_size),
        cb_cuda_graph=args.cb_cuda_graph,
        cb_cuda_graph_buckets=cb_buckets,
        lora_adapters=lora_map,
    )
    return _serve_engine(engine, args)


def _serve_engine(engine: W4A16ServerEngine, args) -> int:
    effective_api_key = args.api_key or os.environ.get("W4A16_API_KEY")
    server = create_server(
        engine,
        host=args.host,
        port=args.port,
        quiet=args.quiet,
        api_key=effective_api_key,
    )
    actual_host, actual_port = server.server_address[:2]
    print(
        f"[w4a16-serve] ready on http://{actual_host}:{actual_port} "
        f"(capture={getattr(engine.decoder, 'capture_s', 0.0):.2f}s, "
        f"checkpoint={bool(getattr(engine, 'loaded_from_checkpoint', False))})",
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


def _save_checkpoint_cli(args) -> int:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import w4a16_triton as w4

    torch_dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch_dtype)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch_dtype)
    model = model.eval()
    if args.group_size and args.group_size > 0:
        model, _ = w4.quantize_model_w4a16(model, group_size=args.group_size, fuse_all=getattr(args, "fuse_all", False))
    else:
        raise SystemExit("--save-checkpoint requires --group-size > 0")
    manifest = save_serving_checkpoint(
        model, tokenizer, args.save_checkpoint, base_model=args.model,
        meta={"group_size": int(args.group_size)},
    )
    print(
        f"[w4a16-serve] saved serving checkpoint to {os.path.abspath(args.save_checkpoint)} "
        f"({manifest.get('weights_file')})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
