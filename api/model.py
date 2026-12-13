import json
import os
from pathlib import Path

import torch
from torch import nn
from huggingface_hub import hf_hub_download

class CausalBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x):
        length = x.shape[1]
        mask = torch.ones(length, length, dtype=torch.bool, device=x.device).triu(1)
        y = self.norm1(x)
        x = x + self.attn(y, y, y, attn_mask=mask, need_weights=False)[0]
        return x + self.ff(self.norm2(x))

class BachiTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        vocab, width, layers, heads, context = 512, 824, 3, 8, 128
        self.vocab, self.width, self.context = vocab, width, context
        self.token_embedding = nn.Embedding(vocab, width)
        self.position_embedding = nn.Embedding(context, width)
        self.blocks = nn.ModuleList(CausalBlock(width, heads) for _ in range(layers))
        self.final_norm = nn.LayerNorm(width)
        self.lm_bias = nn.Parameter(torch.zeros(vocab))

    def forward(self, tokens):
        pos = torch.arange(tokens.shape[1], device=tokens.device)
        x = self.token_embedding(tokens) + self.position_embedding(pos)[None, :, :]
        for block in self.blocks:
            x = block(x)
        return torch.nn.functional.linear(self.final_norm(x), self.token_embedding.weight, self.lm_bias)

def encode(text, merges):
    ids = list(text.encode("utf-8"))
    for new_id, (a, b) in enumerate(merges, start=256):
        out, i = [], 0
        while i < len(ids):
            if i + 1 < len(ids) and ids[i] == a and ids[i + 1] == b:
                out.append(new_id); i += 2
            else:
                out.append(ids[i]); i += 1
        ids = out
    return ids

def decode(ids, merges):
    pieces = {i: bytes([i]) for i in range(256)}
    for token, (a, b) in enumerate(merges, start=256):
        pieces[token] = pieces[a] + pieces[b]
    return b"".join(pieces[i] for i in ids).decode("utf-8", errors="replace")

class ModelRuntime:
    def __init__(self):
        repo = os.environ["HF_MODEL_REPO"]
        revision = os.getenv("MODEL_REVISION", "main")
        weights_path = hf_hub_download(repo_id=repo, filename="bachi-100m.weights.pt", revision=revision)
        tokenizer_path = hf_hub_download(repo_id=repo, filename="tokenizer.json", revision=revision)
        self.merges = json.loads(Path(tokenizer_path).read_text(encoding="utf-8"))["merges"]
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = BachiTransformer().to(self.device)
        state = torch.load(weights_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()

    @torch.inference_mode()
    def reply(self, messages, max_new_tokens=80):
        prompt_lines = []
        for item in messages[-4:]:
            role = "User" if item["role"] == "user" else "Bachi"
            prompt_lines.append(f"{role}: {item['content']}")
        prompt = "\n".join(prompt_lines) + "\nBachi:"
        ids = encode(prompt, self.merges)
        if len(ids) >= self.model.context:
            ids = ids[-(self.model.context - 1):]
        result = list(ids)
        for _ in range(max_new_tokens):
            x = torch.tensor([result[-self.model.context:]], dtype=torch.long, device=self.device)
            logits = self.model(x)[0, -1].float()
            nxt = int(torch.argmax(logits))
            result.append(nxt)
        answer = decode(result[len(ids):], self.merges).strip()
        for marker in ("\nUser:", "\nBachi:"):
            if marker in answer:
                answer = answer.split(marker, 1)[0].strip()
        return answer or "I couldn't form a response yet. Please try a simpler question."
