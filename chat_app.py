#!/usr/bin/env python3
"""Local chat application for the V4 clinical protocol lookup model.

Two interfaces share one inference engine:

    python chat_app.py --cli
    python chat_app.py                 # browser UI at http://127.0.0.1:7860

The browser UI is vanilla HTML/CSS/JS served by Python's standard library. No
web framework is required. Model inference uses the pinned target model and,
when available, Adapter B. This is a local educational/reference demo, not a
medical device. Generated answers are wrapped with the mandatory disclaimer.
"""

from __future__ import annotations

import argparse
import importlib.metadata as metadata
import importlib.util
import json
import math
import os
import sys
import threading
import time
import traceback
import webbrowser
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import CONFIG  # noqa: E402
from reproducibility import seed_everything  # noqa: E402


UI_PATH = ROOT / "chat_ui.html"
MIN_NEW_TOKENS = 16
MAX_NEW_TOKENS = 512
MAX_BODY_BYTES = 2_000_000
MAX_MESSAGE_CHARS = 20_000
MAX_HISTORY_MESSAGES = 40


class AppError(RuntimeError):
    """A user-facing application error."""


class RuntimeUnavailable(AppError):
    """The local machine cannot load the requested model configuration."""


class ChatInputError(ValueError):
    """Invalid chat input or generation options."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def adapter_available() -> bool:
    adapter_dir = CONFIG.paths.adapter
    config_ok = (adapter_dir / "adapter_config.json").is_file()
    weights_ok = any(
        (adapter_dir / name).is_file()
        for name in ("adapter_model.safetensors", "adapter_model.bin")
    )
    return config_ok and weights_ok


def package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def dependency_snapshot(require_adapter: bool = False) -> dict[str, Any]:
    names = ["torch", "transformers", "accelerate"]
    if require_adapter:
        names.append("peft")
    available = {name: bool(importlib.util.find_spec(name)) for name in names}
    # bitsandbytes is optional and relevant only for CUDA 4-bit inference.
    available["bitsandbytes"] = bool(importlib.util.find_spec("bitsandbytes"))
    versions = {name: package_version(name) for name in available}
    return {"modules": available, "versions": versions}


def ensure_disclaimer(raw_output: str) -> tuple[str, bool]:
    """Return display text with the exact disclaimer once; preserve raw text."""

    disclaimer = CONFIG.dataset.disclaimer
    stripped = raw_output.strip()
    if not stripped:
        return disclaimer, True
    if disclaimer in stripped:
        return stripped, False
    return stripped + "\n\n" + disclaimer, True


def load_suggestions() -> list[dict[str, str]]:
    """Load the three final baseline prompts for one-click UI/CLI suggestions."""

    try:
        registry = json.loads(CONFIG.prompts.baseline_registry.read_text(encoding="utf-8"))
        return [
            {"id": prompt["id"], "text": prompt["prompt"]}
            for prompt in registry.get("prompts", [])
            if prompt.get("prompt")
        ]
    except (OSError, json.JSONDecodeError, KeyError):
        return []


def _parse_device(torch: Any, requested: str) -> Any:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeUnavailable(
            "CUDA was requested but PyTorch reports no available CUDA device. "
            "Use --device cpu for a slower CPU fallback."
        )
    return device


def _resolve_precision(torch: Any, device: Any, requested: str) -> str:
    if requested == "auto":
        if device.type == "cuda":
            return "4bit" if importlib.util.find_spec("bitsandbytes") else "bf16"
        return "fp32"
    if requested == "4bit" and device.type != "cuda":
        raise RuntimeUnavailable("4-bit NF4 inference requires a CUDA GPU; use --precision bf16 or fp32 on CPU.")
    return requested


def _resolve_mode(requested: str) -> str:
    available = adapter_available()
    if requested == "adapter" and not available:
        raise RuntimeUnavailable(
            "Adapter B weights were not found in artifacts/adapter_b/. "
            "Train or copy adapter_config.json plus adapter_model.safetensors first, "
            "or use --mode base / --mode auto."
        )
    if requested == "auto":
        return "adapter" if available else "base"
    return requested


def run_check(args: argparse.Namespace) -> int:
    """Check dependencies, device intent, and adapter availability without loading weights."""

    mode = args.mode
    try:
        resolved_mode = _resolve_mode(mode)
    except RuntimeUnavailable as error:
        print(f"ERROR: {error}")
        return 2
    deps = dependency_snapshot(require_adapter=resolved_mode == "adapter")
    blockers: list[str] = []
    for name, present in deps["modules"].items():
        if name == "bitsandbytes":
            continue
        if not present:
            blockers.append(f"Missing Python package: {name}")
    if args.precision == "4bit" and not deps["modules"]["bitsandbytes"]:
        blockers.append("4-bit inference requested but bitsandbytes is not installed.")
    if args.precision == "4bit" and args.device == "cpu":
        blockers.append("4-bit inference cannot run on CPU; use --device auto or --device cuda.")
    print("V4 Clinical Protocol Lookup — chat dependency check")
    print("=" * 54)
    print(f"Python: {sys.version.split()[0]}  ({sys.executable})")
    print(f"Platform: {os.name} / {sys.platform}")
    print(f"Requested mode: {mode} -> resolved: {resolved_mode}")
    print(f"Requested device: {args.device} | requested precision: {args.precision}")
    print(f"Adapter B files available: {adapter_available()}")
    for name, present in deps["modules"].items():
        print(f"  {name:<14} {'OK' if present else 'MISSING':<8} {deps['versions'][name] or ''}")
    if resolved_mode == "base" and not adapter_available():
        print("Note: Adapter B is not present; base-model chat is still valid for this demo.")
    if blockers:
        print("\nBLOCKED — fix these before launching:")
        for blocker in blockers:
            print(f"- {blocker}")
        print("\nInstall the model runtime from the project root, for example:")
        print("  python -m pip install -r requirements.txt")
        print("The first model run downloads the pinned Qwen weights/tokenizer from Hugging Face.")
        return 2
    print("\nDEPENDENCIES READY (weights will load on launch).")
    print("Run:  python chat_app.py --cli")
    print("Or:   python chat_app.py            # opens browser UI")
    return 0


class ChatEngine:
    """Thread-safe, stateful-free chat completion over a loaded HF model."""

    def __init__(
        self,
        tokenizer: Any,
        model: Any,
        torch_module: Any,
        info: dict[str, Any],
        *,
        context_tokens: int,
        default_max_new_tokens: int,
        default_temperature: float,
        default_top_p: float,
    ) -> None:
        self.tokenizer = tokenizer
        self.model = model
        self.torch = torch_module
        self.info = info
        self.context_tokens = context_tokens
        self.default_max_new_tokens = default_max_new_tokens
        self.default_temperature = default_temperature
        self.default_top_p = default_top_p
        self.device = next(model.parameters()).device
        self.lock = threading.Lock()

    def public_info(self) -> dict[str, Any]:
        return {
            **self.info,
            "context_tokens": self.context_tokens,
            "default_max_new_tokens": self.default_max_new_tokens,
            "default_temperature": self.default_temperature,
            "default_top_p": self.default_top_p,
            "disclaimer": CONFIG.dataset.disclaimer,
            "max_new_tokens_limit": MAX_NEW_TOKENS,
            "scope_note": "Local reference/educational demo; outputs require professional checking.",
        }

    def _validated_messages(self, messages: Any) -> list[dict[str, str]]:
        if not isinstance(messages, list) or not messages:
            raise ChatInputError("'messages' must be a non-empty list.")
        if len(messages) > MAX_HISTORY_MESSAGES:
            raise ChatInputError(f"Conversation too long; clear it or keep at most {MAX_HISTORY_MESSAGES} messages.")
        clean: list[dict[str, str]] = []
        for index, message in enumerate(messages):
            if not isinstance(message, dict):
                raise ChatInputError(f"Message {index} must be an object.")
            role = message.get("role")
            content = message.get("content")
            expected = "user" if index % 2 == 0 else "assistant"
            if role not in {"user", "assistant"} or role != expected:
                raise ChatInputError("Messages must alternate user/assistant and start/end with a user turn.")
            if not isinstance(content, str) or not content.strip():
                raise ChatInputError(f"Message {index} has empty or non-string content.")
            if len(content) > MAX_MESSAGE_CHARS:
                raise ChatInputError(f"Message {index} is too long ({len(content)} characters; maximum {MAX_MESSAGE_CHARS}).")
            clean.append({"role": role, "content": content.strip()})
        if clean[-1]["role"] != "user":
            raise ChatInputError("The last message must be a user message.")
        return clean

    @staticmethod
    def _number_option(value: Any, name: str, default: float | int, low: float, high: float, integer: bool = False) -> float | int:
        if value is None:
            return default
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ChatInputError(f"{name} must be numeric.")
        if not math.isfinite(float(value)) or float(value) < low or float(value) > high:
            raise ChatInputError(f"{name} must be between {low} and {high}.")
        return int(value) if integer else float(value)

    def chat(
        self,
        messages: Any,
        *,
        temperature: Any = None,
        max_new_tokens: Any = None,
        top_p: Any = None,
    ) -> dict[str, Any]:
        clean = self._validated_messages(messages)
        temperature_value = float(self._number_option(temperature, "temperature", self.default_temperature, 0.0, 2.0))
        top_p_value = float(self._number_option(top_p, "top_p", self.default_top_p, 0.05, 1.0))
        max_tokens = int(self._number_option(max_new_tokens, "max_new_tokens", self.default_max_new_tokens, MIN_NEW_TOKENS, MAX_NEW_TOKENS, integer=True))

        # Drop oldest complete user/assistant pairs only if the rendered history
        # would consume the context budget reserved for the prompt plus output.
        context_messages = list(clean)
        while True:
            rendered = self.tokenizer.apply_chat_template(
                context_messages, tokenize=False, add_generation_prompt=True
            )
            input_ids = self.tokenizer(rendered, add_special_tokens=False)["input_ids"]
            if len(input_ids) + max_tokens <= self.context_tokens:
                break
            if len(context_messages) <= 1:
                raise ChatInputError(
                    "This message is too long for the configured context window. "
                    "Shorten it or launch with a larger --context-tokens value."
                )
            # Remove the oldest user+assistant pair, preserving the final user turn.
            context_messages = context_messages[2:]

        try:
            encoding = self.tokenizer(rendered, return_tensors="pt", add_special_tokens=False)
            encoding = {key: value.to(self.device) for key, value in encoding.items()}
        except Exception as error:
            raise AppError(f"Could not tokenize the conversation: {error}") from error

        torch = self.torch
        seed_everything(CONFIG.seed)
        kwargs: dict[str, Any] = {
            "max_new_tokens": max_tokens,
            "repetition_penalty": 1.0,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "use_cache": True,
        }
        if temperature_value == 0.0:
            kwargs.update(do_sample=False, num_beams=1)
        else:
            kwargs.update(
                do_sample=True,
                temperature=temperature_value,
                top_p=top_p_value,
                top_k=0,
                num_beams=1,
            )

        with self.lock:
            try:
                if torch.cuda.is_available() and self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                start = time.perf_counter()
                with torch.inference_mode():
                    sequence = self.model.generate(**encoding, **kwargs)
                if torch.cuda.is_available() and self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                elapsed = max(time.perf_counter() - start, 1e-9)
            except torch.cuda.OutOfMemoryError as error:
                torch.cuda.empty_cache()
                raise AppError(
                    "The GPU ran out of memory during generation. Try a shorter message, "
                    "smaller --max-new-tokens, --precision 4bit, or --context-tokens 1024."
                ) from error
            except Exception as error:
                raise AppError(f"Generation failed: {error}") from error

            input_length = int(encoding["input_ids"].shape[1])
            generated_ids = sequence[0, input_length:].detach().cpu()
            generated_tokens = int(generated_ids.numel())
            raw_reply = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
            reply, appended = ensure_disclaimer(raw_reply)

        return {
            "reply": reply,
            "raw_reply": raw_reply,
            "disclaimer_appended": appended,
            "usage": {
                "input_tokens": input_length,
                "generated_tokens": generated_tokens,
                "elapsed_seconds": round(elapsed, 4),
                "tokens_per_second": round(generated_tokens / elapsed, 3),
                "max_new_tokens": max_tokens,
                "temperature": temperature_value,
                "top_p": top_p_value,
                "history_messages_used": len(context_messages),
                "history_messages_received": len(clean),
                "history_trimmed": len(context_messages) < len(clean),
                "max_new_tokens_reached": generated_tokens >= max_tokens,
            },
        }


def load_engine(args: argparse.Namespace) -> ChatEngine:
    """Import the ML runtime and load the pinned base + optional adapter once."""

    deps = dependency_snapshot(require_adapter=_resolve_mode(args.mode) == "adapter")
    required = ["torch", "transformers", "accelerate"]
    if _resolve_mode(args.mode) == "adapter":
        required.append("peft")
    missing = [name for name in required if not deps["modules"].get(name)]
    if missing:
        raise RuntimeUnavailable(
            "Missing required Python packages: " + ", ".join(missing)
            + ". Install them with: python -m pip install -r requirements.txt"
        )
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as error:
        raise RuntimeUnavailable(f"Could not import the ML runtime: {error}") from error

    device = _parse_device(torch, args.device)
    precision = _resolve_precision(torch, device, args.precision)
    mode = _resolve_mode(args.mode)
    if precision == "4bit" and not deps["modules"].get("bitsandbytes"):
        raise RuntimeUnavailable(
            "4-bit NF4 inference requires bitsandbytes. Install requirements or use "
            "--precision bf16 on CUDA / --precision fp32 on CPU."
        )

    load_device: Any = "cpu"
    if device.type == "cuda":
        index = 0 if device.index is None else int(device.index)
        if index >= torch.cuda.device_count():
            raise RuntimeUnavailable(f"CUDA device {index} does not exist on this machine.")
        torch.cuda.set_device(index)
        load_device = index
        device = torch.device(f"cuda:{index}")

    dtype = torch.float32 if precision == "fp32" else torch.bfloat16
    load_kwargs: dict[str, Any] = {
        "revision": CONFIG.model.target_revision,
        "trust_remote_code": CONFIG.model.trust_remote_code,
        "device_map": {"": load_device},
        "low_cpu_mem_usage": True,
    }
    if precision == "4bit":
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        load_kwargs["torch_dtype"] = torch.bfloat16
    else:
        load_kwargs["torch_dtype"] = dtype

    print("Loading the local assistant… this can take a while on first launch.", flush=True)
    print(f"  Model: {CONFIG.model.target_id} @ {CONFIG.model.target_revision[:12]}…", flush=True)
    print(f"  Requested mode: {mode} | precision: {precision} | device: {device}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(
        CONFIG.model.tokenizer_id,
        revision=CONFIG.model.target_revision,
        trust_remote_code=CONFIG.model.trust_remote_code,
        use_fast=True,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None or tokenizer.eos_token_id is None:
        raise RuntimeUnavailable("The target tokenizer does not define pad/eos token IDs.")
    base = AutoModelForCausalLM.from_pretrained(
        CONFIG.model.target_id,
        **load_kwargs,
    )
    adapter_loaded = False
    if mode == "adapter":
        from peft import PeftModel

        base = PeftModel.from_pretrained(base, str(CONFIG.paths.adapter), is_trainable=False)
        adapter_loaded = True
    base.eval()

    try:
        first_device = next(base.parameters()).device
    except StopIteration as error:
        raise RuntimeUnavailable("The loaded model has no parameters.") from error
    parameter_count = sum(parameter.numel() for parameter in base.parameters())
    dtype_count: dict[str, int] = {}
    for parameter in base.parameters():
        key = str(parameter.dtype)
        dtype_count[key] = dtype_count.get(key, 0) + parameter.numel()
    info = {
        "app": "V4 Clinical Protocol Lookup — local chat",
        "generated_at_utc": utc_now(),
        "base_model_id": CONFIG.model.target_id,
        "base_model_revision": CONFIG.model.target_revision,
        "requested_mode": args.mode,
        "resolved_mode": "adapter_b" if adapter_loaded else "base_model",
        "adapter_loaded": adapter_loaded,
        "adapter_name": CONFIG.adapter.name if adapter_loaded else None,
        "device": str(first_device),
        "precision": precision,
        "quantization": (
            "4-bit NF4, bfloat16 compute" if precision == "4bit" else "none"
        ),
        "loaded_parameter_count": int(parameter_count),
        "loaded_parameter_dtypes": dtype_count,
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
    }
    print(
        f"Ready: {info['resolved_mode']} | {info['precision']} | {info['device']}",
        flush=True,
    )
    return ChatEngine(
        tokenizer,
        base,
        torch,
        info,
        context_tokens=args.context_tokens,
        default_max_new_tokens=args.max_new_tokens,
        default_temperature=args.temperature,
        default_top_p=args.top_p,
    )


def cli_banner(engine: ChatEngine) -> None:
    info = engine.public_info()
    print()
    print("V4 Clinical Protocol Lookup — local CLI")
    print("=" * 62)
    print(f"Mode      : {info['resolved_mode']}")
    print(f"Precision : {info['precision']} | device: {info['device']}")
    print(f"Context   : {info['context_tokens']} tokens | max new tokens: {info['default_max_new_tokens']}")
    print("Commands  : /help, /status, /clear, /exit")
    print("Educational/reference demo. Verify every answer against the source guideline.")
    print("=" * 62)


def run_cli(engine: ChatEngine, args: argparse.Namespace) -> int:
    cli_banner(engine)
    history: list[dict[str, str]] = []
    suggestions = load_suggestions()
    while True:
        try:
            user_text = input("\nYou> ").strip()
        except EOFError:
            print("\nGoodbye.")
            return 0
        except KeyboardInterrupt:
            print("\nGoodbye.")
            return 0
        if not user_text:
            continue
        command = user_text.lower()
        if command in {"/exit", "/quit", "exit", "quit"}:
            print("Goodbye.")
            return 0
        if command in {"/clear", "/reset"}:
            history.clear()
            print("Conversation cleared.")
            continue
        if command == "/help":
            print("Enter a clinical question. /clear resets history; /status shows model settings; /exit closes.")
            print("Ctrl+C exits. Generated answers always include the disclaimer.")
            continue
        if command == "/status":
            info = engine.public_info()
            print(json.dumps({key: info[key] for key in (
                "base_model_id", "resolved_mode", "precision", "device", "context_tokens",
                "default_max_new_tokens", "default_temperature", "default_top_p",
            )}, indent=2))
            continue
        if command.startswith("/"):
            print("Unknown command. Use /help, /status, /clear, or /exit.")
            continue
        history.append({"role": "user", "content": user_text})
        try:
            result = engine.chat(
                history,
                temperature=args.temperature,
                max_new_tokens=args.max_new_tokens,
                top_p=args.top_p,
            )
        except (ChatInputError, AppError) as error:
            history.pop()
            print(f"Error: {error}")
            if not history and suggestions:
                print("Tip: try one of the saved baseline prompts, for example:")
                print(f"  {suggestions[0]['text']}")
            continue
        reply = result["reply"]
        history.append({"role": "assistant", "content": reply})
        usage = result["usage"]
        print(f"\nAssistant> {reply}\n")
        suffix = " | history trimmed" if usage["history_trimmed"] else ""
        print(
            f"[{usage['generated_tokens']} tokens in {usage['elapsed_seconds']:.2f}s, "
            f"{usage['tokens_per_second']:.1f} tok/s{suffix}]"
        )


class ChatRequestHandler(BaseHTTPRequestHandler):
    server_version = "V4Chat/1.0"

    def log_message(self, format: str, *args: Any) -> None:
        if getattr(self.server, "quiet", False):
            return
        print(f"[HTTP] {self.address_string()} — {format % args}", flush=True)

    def _send_bytes(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, body, "application/json; charset=utf-8")

    def do_GET(self) -> None:  # noqa: N802
        path = urlsplit(self.path).path
        if path in {"/", "/index.html"}:
            try:
                body = Path(self.server.ui_path).read_bytes()  # type: ignore[attr-defined]
            except OSError:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Browser UI file is missing."})
                return
            self._send_bytes(HTTPStatus.OK, body, "text/html; charset=utf-8")
            return
        if path == "/api/status":
            engine: ChatEngine = self.server.engine  # type: ignore[attr-defined]
            self._send_json(
                HTTPStatus.OK,
                {
                    **engine.public_info(),
                    "suggestions": getattr(self.server, "suggestions", []),
                },
            )
            return
        if path == "/favicon.ico":
            self.send_response(HTTPStatus.NO_CONTENT)
            self.end_headers()
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found."})

    def do_POST(self) -> None:  # noqa: N802
        path = urlsplit(self.path).path
        if path != "/api/chat":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length."})
            return
        if length <= 0 or length > MAX_BODY_BYTES:
            self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "Request body is empty or too large."})
            return
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("Request body must be a JSON object.")
            options = payload.get("options", {})
            if options is None:
                options = {}
            if not isinstance(options, dict):
                raise ValueError("options must be an object.")
            engine: ChatEngine = self.server.engine  # type: ignore[attr-defined]
            result = engine.chat(
                payload.get("messages"),
                temperature=options.get("temperature"),
                max_new_tokens=options.get("max_new_tokens"),
                top_p=options.get("top_p"),
            )
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError, ChatInputError) as error:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
            return
        except AppError as error:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(error)})
            return
        except Exception:
            traceback.print_exc()
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Unexpected server error; see the terminal."})
            return
        self._send_json(HTTPStatus.OK, result)


class ChatHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def create_web_server(
    host: str,
    port: int,
    engine: Any,
    suggestions: list[dict[str, str]],
    ui_path: Path = UI_PATH,
    quiet: bool = False,
) -> ChatHTTPServer:
    """Create a configured local chat server (also used by tests with fake engines)."""

    server = ChatHTTPServer((host, port), ChatRequestHandler)
    server.engine = engine  # type: ignore[attr-defined]
    server.suggestions = suggestions  # type: ignore[attr-defined]
    server.ui_path = str(ui_path)  # type: ignore[attr-defined]
    server.quiet = quiet  # type: ignore[attr-defined]
    return server


def run_browser(engine: ChatEngine, args: argparse.Namespace) -> int:
    if not UI_PATH.is_file():
        raise RuntimeUnavailable(f"Browser UI file is missing: {UI_PATH}")
    chosen: ChatHTTPServer | None = None
    actual_port = args.port
    if args.port == 0:
        candidate_ports = [0]
    elif args.port == 7860:
        # The default port is popular; find the next free one automatically.
        candidate_ports = list(range(args.port, args.port + 21))
    else:
        candidate_ports = [args.port]
    for candidate in candidate_ports:
        try:
            chosen = create_web_server(args.host, candidate, engine, load_suggestions(), UI_PATH, quiet=args.quiet)
            actual_port = int(chosen.server_address[1])
            break
        except OSError as error:
            if candidate == candidate_ports[-1]:
                raise RuntimeUnavailable(
                    f"Could not bind the browser server to {args.host}:{candidate}: {error}"
                ) from error
    assert chosen is not None
    display_host = "127.0.0.1" if args.host in {"0.0.0.0", "::"} else args.host
    if ":" in display_host and not display_host.startswith("["):
        display_host = f"[{display_host}]"
    url = f"http://{display_host}:{actual_port}/"
    info = engine.public_info()
    print()
    print("V4 Clinical Protocol Lookup — browser chat")
    print("=" * 60)
    print(f"Mode      : {info['resolved_mode']} | precision: {info['precision']} | device: {info['device']}")
    print(f"Open      : {url}")
    print("Stop      : Ctrl+C in this terminal")
    print("Educational/reference demo. Verify every answer against the source guideline.")
    print("=" * 60, flush=True)
    if args.host not in {"127.0.0.1", "localhost", "::1"}:
        print("Notice: this binds beyond localhost; other network clients can reach it. No authentication is provided.", flush=True)
    if args.open:
        timer = threading.Timer(0.7, lambda: webbrowser.open(url, new=2))
        timer.daemon = True
        timer.start()
    try:
        chosen.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        print("\nStopping chat server…")
    finally:
        chosen.server_close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the local V4 Clinical Protocol Lookup assistant. Default: browser UI. "
            "Use --cli for a terminal chat. Pinned Qwen target weights download on first use."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--cli", action="store_true", help="Use the interactive terminal chat instead of the browser UI.")
    parser.add_argument("--check", action="store_true", help="Check dependencies/artifacts without downloading or loading a model.")
    parser.add_argument("--mode", choices=["auto", "base", "adapter"], default="auto", help="Use base weights or Adapter B (auto prefers the adapter when present).")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "cuda:0", "cuda:1", "cuda:2", "cuda:3"], default="auto", help="Inference device. CPU works without CUDA but is slower.")
    parser.add_argument("--precision", choices=["auto", "4bit", "bf16", "fp32"], default="auto", help="auto: 4-bit NF4 on CUDA when bitsandbytes is available; otherwise bf16 on CUDA or fp32 on CPU.")
    parser.add_argument("--context-tokens", type=int, default=2048, help="Maximum prompt+output token budget used for history trimming.")
    parser.add_argument("--max-new-tokens", type=int, default=150, help="Default maximum answer length.")
    parser.add_argument("--temperature", type=float, default=0.0, help="0 = deterministic greedy; positive enables sampling (0–2).")
    parser.add_argument("--top-p", type=float, default=0.9, help="Top-p used only when temperature > 0.")
    parser.add_argument("--host", default="127.0.0.1", help="Browser server bind address; loopback is the safe default.")
    parser.add_argument("--port", type=int, default=7860, help="Browser server port; the default 7860 tries the next 20 ports if busy. Use 0 for any free port.")
    parser.add_argument("--open", action=argparse.BooleanOptionalAction, default=True, help="Open the browser automatically (use --no-open on headless systems).")
    parser.add_argument("--quiet", action="store_true", help="Suppress HTTP request access logs.")
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if args.max_new_tokens < MIN_NEW_TOKENS or args.max_new_tokens > MAX_NEW_TOKENS:
        raise SystemExit(f"--max-new-tokens must be between {MIN_NEW_TOKENS} and {MAX_NEW_TOKENS}.")
    if not math.isfinite(args.temperature) or not (0.0 <= args.temperature <= 2.0):
        raise SystemExit("--temperature must be between 0 and 2.")
    if not math.isfinite(args.top_p) or not (0.05 <= args.top_p <= 1.0):
        raise SystemExit("--top-p must be between 0.05 and 1.0.")
    if args.context_tokens < 256:
        raise SystemExit("--context-tokens must be at least 256.")
    if args.port < 0 or args.port > 65535:
        raise SystemExit("--port must be between 0 and 65535.")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_args(args)
    if args.check:
        return run_check(args)
    try:
        engine = load_engine(args)
        if args.cli:
            return run_cli(engine, args)
        return run_browser(engine, args)
    except RuntimeUnavailable as error:
        print(f"\nUnable to start chat: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nStopped.")
        return 130
    except Exception as error:
        print(f"\nFailed to start chat: {type(error).__name__}: {error}", file=sys.stderr)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
