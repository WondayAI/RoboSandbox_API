"""Minimal TITO (Token-In-Token-Out) VLM ChatML + XML Tool-Call codec.

- Renders system prompt + ``<tools>`` declarations + user / assistant / ``<tool_response>``
  turns in ChatML format with inline ``<|vision_start|><|image_pad|><|vision_end|>``.
- Splices previously sampled assistant ``output_ids`` verbatim into subsequent
  turns (TITO) so multi-turn prompt prefixes stay token-for-token identical
  between SGLang rollout and actor training.
- Maintains separate ``engine_token_ids`` (1 ``<|image_pad|>`` per image for
  SGLang ``/generate``) and ``token_ids`` (expanded patch count for HF/Slime actor).
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from .tools import ToolSpec

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_XML_TOOL_CALL_RE = re.compile(
    r"<tool_call>\s*<function=([^>\n]+)>(.*?)</function>\s*</tool_call>", re.DOTALL
)
_XML_PARAM_RE = re.compile(r"<parameter=([^>\n]+)>(.*?)</parameter>", re.DOTALL)
_JSON_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


@dataclass(frozen=True)
class ParsedToolCall:
    """One tool invocation decoded from an assistant ReAct turn."""

    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class DecodedReply:
    """Structured thought, text, and tool calls decoded from model output."""

    thought: str
    text: str
    tool_calls: tuple[ParsedToolCall, ...]
    raw_text: str


@dataclass
class ChatMessage:
    """Minimal multi-modal message stored in the ReAct conversation buffer."""

    role: str  # "system" | "user" | "assistant" | "tool"
    text: str = ""
    images: list[bytes] = field(default_factory=list)
    tool_name: str | None = None
    # Sampled token IDs attached to assistant turns for exact TITO splicing.
    sampled_token_ids: tuple[int, ...] | None = None


@dataclass(frozen=True)
class EncodedPrompt:
    """Tokenized prompt plus multimodal inputs for both SGLang and actor training."""

    token_ids: tuple[int, ...]
    engine_token_ids: tuple[int, ...]
    image_data: tuple[str, ...]
    multimodal_inputs: dict[str, Any]


def parse_react_reply(raw_text: str, tools: Sequence[ToolSpec] = ()) -> DecodedReply:
    """Parse ``<think>`` and XML (or JSON fallback) ``<tool_call>`` blocks."""
    param_schemas = {
        t.name: t.input_schema.get("properties", {}) for t in tools
    }
    thoughts = [m.strip() for m in _THINK_RE.findall(raw_text) if m.strip()]
    body = _THINK_RE.sub("", raw_text)
    if "</think>" in body:
        lead, body = body.split("</think>", 1)
        if lead.strip():
            thoughts.insert(0, lead.strip())

    calls: list[ParsedToolCall] = []
    for match in _XML_TOOL_CALL_RE.finditer(body):
        name = match.group(1).strip()
        schemas = param_schemas.get(name, {})
        args: dict[str, Any] = {}
        for key, raw_val in _XML_PARAM_RE.findall(match.group(2)):
            k = key.strip()
            v_str = raw_val.strip("\n")
            if schemas.get(k, {}).get("type") == "string":
                args[k] = v_str
            else:
                try:
                    args[k] = json.loads(v_str)
                except ValueError:
                    args[k] = v_str
        calls.append(ParsedToolCall(name=name, arguments=args))

    if not calls:
        # Fallback: JSON payload inside <tool_call>{"name": ..., "arguments": ...}</tool_call>
        for match in _JSON_TOOL_CALL_RE.finditer(body):
            try:
                obj = json.loads(match.group(1))
            except ValueError:
                continue
            if isinstance(obj, Mapping) and obj.get("name"):
                raw_args = obj.get("arguments") or obj.get("args") or {}
                calls.append(
                    ParsedToolCall(
                        name=str(obj["name"]).strip(),
                        arguments=dict(raw_args) if isinstance(raw_args, Mapping) else {},
                    )
                )

    remainder = _XML_TOOL_CALL_RE.sub("", body)
    remainder = _JSON_TOOL_CALL_RE.sub("", remainder).strip()
    return DecodedReply(
        thought="\n".join(thoughts),
        text=remainder,
        tool_calls=tuple(calls),
        raw_text=raw_text,
    )


def format_tools_prompt(tools: Sequence[ToolSpec]) -> str:
    """Format tool declarations in Qwen3.5 XML tool-calling syntax."""
    if not tools:
        return ""
    decls = "\n".join(
        json.dumps(
            {
                "name": t.name,
                "description": t.description,
                "parameters": t.input_schema,
            },
            sort_keys=True,
            ensure_ascii=True,
        )
        for t in tools
    )
    return (
        "\n\n# Tools\n\nAvailable functions:\n<tools>\n"
        f"{decls}\n</tools>\n\n"
        "Call a function with:\n"
        "<tool_call>\n"
        "<function=NAME>\n"
        "<parameter=KEY>VALUE</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )


def _merge_mm_inputs(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not items:
        return {}
    if len(items) == 1:
        return dict(items[0])
    import torch

    merged: dict[str, Any] = {}
    for key in items[0]:
        vals = [item[key] for item in items]
        if isinstance(vals[0], torch.Tensor):
            merged[key] = torch.cat(vals, dim=0)
        else:
            import numpy as np

            merged[key] = np.concatenate([np.asarray(v) for v in vals], axis=0)
    return merged


class ShmFrameWriter:
    """Content-addressed lossless BMP frame writer to ``/dev/shm`` for fast local SGLang."""

    def __init__(self, root: str | Path = "/dev/shm/robosandbox_demo") -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._written: set[Path] = set()

    def write(self, episode_id: str, bmp_bytes: bytes) -> tuple[str, str]:
        digest = hashlib.blake2b(bmp_bytes, digest_size=12).hexdigest()
        ep_dir = self.root / episode_id
        ep_dir.mkdir(parents=True, exist_ok=True)
        path = ep_dir / f"{digest}.bmp"
        if not path.exists():
            path.write_bytes(bmp_bytes)
            self._written.add(path)
        return f"file://{path}", digest

    def cleanup_episode(self, episode_id: str) -> None:
        import shutil

        shutil.rmtree(self.root / episode_id, ignore_errors=True)

    def close(self) -> None:
        import shutil

        shutil.rmtree(self.root, ignore_errors=True)


class SimpleVLMCodec:
    """Minimal ChatML + TITO multimodal codec for Qwen3.5-VL / SGLang + Slime."""

    im_start = "<|im_start|>"
    im_end = "<|im_end|>"
    vision_start = "<|vision_start|>"
    vision_end = "<|vision_end|>"

    def __init__(
        self,
        *,
        tokenizer: Any,
        image_processor: Any,
        frame_writer: ShmFrameWriter | None = None,
        pixel_values_dtype: str = "bfloat16",
    ) -> None:
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.frame_writer = frame_writer
        self.pixel_values_dtype = pixel_values_dtype
        self.merge_size = int(getattr(image_processor, "merge_size", 2))

        img_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")
        self.image_token_id = int(img_id) if isinstance(img_id, int) and img_id >= 0 else 151655
        eos_ids: list[int] = []
        for tok in (getattr(tokenizer, "eos_token_id", None), "<|im_end|>", "<|endoftext|>"):
            tid = tok if isinstance(tok, int) else tokenizer.convert_tokens_to_ids(tok)
            if isinstance(tid, int) and tid >= 0 and tid not in eos_ids:
                eos_ids.append(tid)
        self.eos_token_ids = tuple(eos_ids)

        self._tok_im_start_user = tuple(self._enc(f"{self.im_start}user\n"))
        self._tok_im_end_nl = tuple(self._enc(f"{self.im_end}\n"))
        self._tok_im_start_assistant = tuple(self._enc(f"{self.im_start}assistant\n"))
        self._tok_vision_start = tuple(self._enc(self.vision_start))
        self._tok_vision_end = tuple(self._enc(self.vision_end))
        self._tok_tool_open = tuple(self._enc("<tool_response>\n"))
        self._tok_tool_close = tuple(self._enc("\n</tool_response>"))
        self._tok_nl = tuple(self._enc("\n"))
        self._frame_cache: dict[str, dict[str, Any]] = {}

    @classmethod
    def from_checkpoint(
        cls,
        model_path: str,
        *,
        image_processor_backend: str = "torchvision",
        frame_writer: ShmFrameWriter | None = None,
        pixel_values_dtype: str = "bfloat16",
    ) -> SimpleVLMCodec:
        from transformers import AutoImageProcessor, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_path)
        image_processor = AutoImageProcessor.from_pretrained(
            model_path, backend=image_processor_backend
        )
        return cls(
            tokenizer=tokenizer,
            image_processor=image_processor,
            frame_writer=frame_writer,
            pixel_values_dtype=pixel_values_dtype,
        )

    def _enc(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def _preprocess_bmp(self, bmp_bytes: bytes, episode_id: str) -> tuple[str, dict[str, Any], int]:
        if self.frame_writer is not None:
            wire_uri, digest = self.frame_writer.write(episode_id, bmp_bytes)
        else:
            digest = hashlib.blake2b(bmp_bytes, digest_size=12).hexdigest()
            wire_uri = "data:image/bmp;base64," + base64.b64encode(bmp_bytes).decode("ascii")

        mm = self._frame_cache.get(digest)
        if mm is None:
            import torch

            with Image.open(io.BytesIO(bmp_bytes)) as img:
                rgb = img.convert("RGB")
            out = self.image_processor(images=[rgb], return_tensors="pt")
            mm = {k: out[k] for k in out.keys()}
            if "pixel_values" in mm and self.pixel_values_dtype == "bfloat16":
                mm["pixel_values"] = mm["pixel_values"].to(dtype=torch.bfloat16)
            if len(self._frame_cache) > 512:
                self._frame_cache.pop(next(iter(self._frame_cache)))
            self._frame_cache[digest] = mm

        patches = 0
        for row in mm["image_grid_thw"]:
            prod = 1
            for v in row:
                prod *= int(v)
            patches += prod
        n_placeholders = patches // (self.merge_size**2)
        return wire_uri, mm, n_placeholders

    def encode(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[ToolSpec],
        *,
        episode_id: str = "ep",
    ) -> EncodedPrompt:
        ids: list[int] = []
        eng_ids: list[int] = []
        image_uris: list[str] = []
        mm_list: list[dict[str, Any]] = []

        def emit_ids(seq: Sequence[int]) -> None:
            ids.extend(seq)
            eng_ids.extend(seq)

        def emit_text(txt: str) -> None:
            if txt:
                emit_ids(self._enc(txt))

        def emit_image(bmp: bytes) -> None:
            uri, mm, n_ph = self._preprocess_bmp(bmp, episode_id)
            image_uris.append(uri)
            mm_list.append(mm)
            emit_ids(self._tok_vision_start)
            ids.extend([self.image_token_id] * n_ph)
            eng_ids.append(self.image_token_id)
            emit_ids(self._tok_vision_end)

        # System header + tool declarations
        sys_text = "\n\n".join(m.text for m in messages if m.role == "system" and m.text)
        header = sys_text + format_tools_prompt(tools)
        if header:
            emit_text(f"{self.im_start}system\n{header}{self.im_end}\n")

        # Conversation turns
        for msg in messages:
            if msg.role == "system":
                continue
            if msg.role == "user":
                emit_ids(self._tok_im_start_user)
                for bmp in msg.images:
                    emit_image(bmp)
                emit_text(msg.text)
                emit_ids(self._tok_im_end_nl)
            elif msg.role == "tool":
                emit_ids(self._tok_im_start_user)
                emit_ids(self._tok_tool_open)
                for bmp in msg.images:
                    emit_image(bmp)
                if msg.images and msg.text:
                    emit_ids(self._tok_nl)
                emit_text(msg.text)
                emit_ids(self._tok_tool_close)
                emit_ids(self._tok_im_end_nl)
            elif msg.role == "assistant":
                emit_ids(self._tok_im_start_assistant)
                if msg.sampled_token_ids is not None:
                    # Exact TITO splice: reuse sampled tokens verbatim!
                    emit_ids(msg.sampled_token_ids)
                    if msg.sampled_token_ids and msg.sampled_token_ids[-1] in self.eos_token_ids:
                        emit_ids(self._tok_nl)
                    else:
                        emit_ids(self._tok_im_end_nl)
                else:
                    emit_text(f"{msg.text}{self.im_end}\n")

        # Open assistant generation prompt
        emit_ids(self._tok_im_start_assistant)
        return EncodedPrompt(
            token_ids=tuple(ids),
            engine_token_ids=tuple(eng_ids),
            image_data=tuple(image_uris),
            multimodal_inputs=_merge_mm_inputs(mm_list),
        )

    def decode_tokens(self, output_ids: Sequence[int]) -> str:
        ids = list(output_ids)
        while ids and ids[-1] in self.eos_token_ids:
            ids.pop()
        return str(self.tokenizer.decode(ids, skip_special_tokens=False))
