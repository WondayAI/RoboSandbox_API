"""Qwen tool calls over SGLang /generate. Preserve sampled IDs for Slime."""

import base64
import json
import re

import numpy as np

from robosandbox_api import decode_rgb_jpeg

from .models import Generation, to_json


def parse_call(text):
    """Qwen emits one XML function with JSON parameter values."""
    body = text.rsplit("</think>", 1)[-1].strip()
    match = re.fullmatch(
        r"<tool_call>\s*<function=(\w+)>\s*(.*?)\s*</function>\s*</tool_call>", body, re.S
    )
    if not match or body.count("<tool_call>") != 1:
        raise ValueError(f"Expected one Qwen tool call, got {body[:300]!r}")
    name, params = match.groups()
    if not params and name in ("get_obs", "finish"):
        return name, {}
    arg = re.fullmatch(r"<parameter=actions>(.*?)</parameter>", params, re.S)
    if not arg or name != "take_action":
        raise ValueError(f"Unexpected parameters for {name}: {params[:300]!r}")
    return name, {"actions": json.loads(arg[1])}


class SGLangModel:
    def __init__(self, *, router_url, model_dir, default_sampling_params, score_centering_top_k=None):
        from transformers import AutoImageProcessor, AutoTokenizer

        self.url = router_url.rstrip("/") + "/generate"
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.processor = AutoImageProcessor.from_pretrained(model_dir, backend="torchvision")
        self.sampling_params = default_sampling_params
        self.top_k = score_centering_top_k

    def encode(self, messages, tools):
        # SGLang expands one image token per frame. Slime needs the expanded patch count.
        images = [image for msg in messages for image in msg.images]
        inputs = None
        if images:
            import torch

            inputs = dict(
                self.processor(images=[decode_rgb_jpeg(im) for im in images], return_tensors="pt")
            )
            inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
            sizes = iter((inputs["image_grid_thw"].prod(dim=1) // self.processor.merge_size**2).tolist())

        wire, tokens = [], []

        def emit(ids):
            wire.extend(ids)
            tokens.extend(ids)

        def text(value):
            emit(self.tokenizer.encode(value, add_special_tokens=False))

        declarations = "\n".join(map(to_json, tools))
        text(
            f"<|im_start|>system\n{messages[0].content}\n<tools>\n{declarations}\n</tools>\n"
            "Call one tool using <tool_call>\n<function=NAME>\n<parameter=KEY>JSON</parameter>"
            "\n</function>\n</tool_call>. Omit parameters for tools without arguments.<|im_end|>\n"
        )
        text(f"<|im_start|>user\n{to_json(messages[1].content)}<|im_end|>\n")
        text("<|im_start|>assistant\n")
        for msg in messages[2:]:
            if msg.role == "assistant":
                emit(msg.content)
                text("\n" if msg.content[-1] == self.tokenizer.eos_token_id else "<|im_end|>\n")
                continue
            text("<|im_start|>user\n<tool_response>\n")
            for _ in msg.images:
                text("<|vision_start|>")
                pad = self.tokenizer.convert_tokens_to_ids("<|image_pad|>")
                wire.append(pad)
                tokens.extend([pad] * next(sizes))
                text("<|vision_end|>")
            text(to_json(msg.content) + "\n</tool_response><|im_end|>\n<|im_start|>assistant\n")

        payload = {"input_ids": wire, "return_logprob": True}
        if images:
            payload["image_data"] = [
                "data:image/jpeg;base64," + base64.b64encode(im).decode() for im in images
            ]
        return payload, tuple(tokens), inputs

    async def __call__(self, messages, tools, *, episode_id, sampling_params):
        import aiohttp

        payload, prompt, inputs = self.encode(messages, tools)
        payload["sampling_params"] = {**self.sampling_params, **(sampling_params or {})}
        if self.top_k is not None:
            payload["top_logprobs_num"] = self.top_k
        headers = {"X-SMG-Routing-Key": episode_id}
        async with aiohttp.ClientSession() as session:
            async with session.post(self.url, json=payload, headers=headers) as response:
                response.raise_for_status()
                result = await response.json()

        meta = result["meta_info"]
        samples = meta["output_token_logprobs"]
        ids = tuple(token[1] for token in samples)
        text = self.tokenizer.decode(ids, skip_special_tokens=False)
        name, arguments = parse_call(text.removesuffix(self.tokenizer.eos_token))
        generation = Generation(
            name,
            arguments,
            prompt,
            ids,
            tuple(token[0] for token in samples),
            finish_reason=meta["finish_reason"]["type"],
            weight_version=meta.get("weight_version"),
            multimodal_inputs=inputs,
        )
        if self.top_k is not None:
            top = meta["output_top_logprobs"]
            if len(top) != len(ids) or any(len(row) != self.top_k for row in top):
                raise ValueError(
                    f"Episode {episode_id}: expected {len(ids)} x {self.top_k} top logprobs"
                )
            generation.topk_token_ids = np.array([[t[1] for t in row] for row in top], dtype=np.int32)
            generation.topk_logprobs = np.array([[t[0] for t in row] for row in top], dtype=np.float32)
        return generation
