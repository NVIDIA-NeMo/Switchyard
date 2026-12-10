# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Loads a router checkpoint and scores one conversation.

A checkpoint directory holds::

    model.safetensors, tokenizer files, ...   sentence-transformers embedding model
    head.pt                                   linear head on the embedding
    router.json                               prompt, render settings and model limits

The score is the probability that the efficient model can take the next call.
"""

from __future__ import annotations

import json
from pathlib import Path

from .render import HFTokenCounter, RenderSettings, render

# Render outside the model lock when the token count leaves this much room; closer
# than that, the exact count with the model's tokenizer runs under the lock.
_ROOM = 16


class EmbeddingRouter:
    def __init__(self, checkpoint: str | Path, device: str = "cuda"):
        import torch
        from sentence_transformers import SentenceTransformer

        path = Path(checkpoint)
        info = json.loads((path / "router.json").read_text())
        meta = info["meta"]
        self.st = SentenceTransformer(
            str(path),
            device=device,
            trust_remote_code=meta.get("trust_remote_code", False),
            model_kwargs={"torch_dtype": torch.float32, "attn_implementation": "sdpa"},
            tokenizer_kwargs={"padding_side": "left"},
        )
        self.st.max_seq_length = meta["max_seq_length"]
        self.st.eval()
        dimension = (
            self.st.get_embedding_dimension()
            if hasattr(self.st, "get_embedding_dimension")
            else self.st.get_sentence_embedding_dimension()
        )
        self.head = torch.nn.Linear(dimension, 1)
        self.head.load_state_dict(torch.load(path / "head.pt", map_location="cpu"))
        self.head.to(device)
        self.prompt = info["prompt"]
        self.settings = RenderSettings.from_dict(info["render"])
        # A private tokenizer copy: the model's own tokenizer is not safe to share across threads.
        self.counter = HFTokenCounter(self.st.tokenizer)

    def prepare(self, messages: list[dict]) -> tuple[str, bool, list[dict]]:
        """Renders the router text. Thread safe, so it can run outside the model lock."""
        text = render(messages, self.settings, self.counter).text
        near = self.counter.count(self.prompt + text) + _ROOM > self.st.max_seq_length
        return text, near, messages

    def score(self, prepared: tuple[str, bool, list[dict]]) -> float:
        """Runs the model. Call one at a time."""
        import torch

        text, near, messages = prepared
        if near:
            text = self._checked_text(messages)
        features = self.st.tokenize([self.prompt + text])
        device = next(self.head.parameters()).device
        features = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in features.items()}
        with torch.no_grad():
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                embedding = self.st(features)["sentence_embedding"]
            return float(torch.sigmoid(self.head(embedding.float()).squeeze(-1))[0])

    def _checked_text(self, messages: list[dict]) -> str:
        text = render(messages, self.settings, self.counter).text
        tokens = self.st.tokenizer(
            self.prompt + text, add_special_tokens=True, truncation=False, verbose=False
        )["input_ids"]
        if len(tokens) > self.st.max_seq_length:
            raise ValueError(
                f"router input is {len(tokens)} tokens, over the model limit {self.st.max_seq_length}"
            )
        return text
