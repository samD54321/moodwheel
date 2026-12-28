"""Lyrics -> all-mpnet-base-v2 sentence embeddings (average over chunks of up to 380 tokens) -> data/features/pmemo_lyrics.npz"""
import numpy as np, torch
from huggingface_hub import snapshot_download
from transformers import AutoModel, AutoTokenizer
from lyrics_text import table
p = snapshot_download("sentence-transformers/all-mpnet-base-v2", revision="e8c3b32edf5434bc2275fc9bab85f82640a19130", allow_patterns=["model.safetensors","config.json","tokenizer*","vocab.txt","special_tokens_map.json"])
tk = AutoTokenizer.from_pretrained(p); dev = "mps" if torch.backends.mps.is_available() else "cpu"; m, info = AutoModel.from_pretrained(p, output_loading_info=True, use_safetensors=True); m = m.eval().to(dev); print("missing", info["missing_keys"])
@torch.inference_mode()
def emb(text):
    b = tk(text or " ", max_length=382, truncation=True, stride=0, return_overflowing_tokens=True, return_tensors="pt", padding=True); b.pop("overflow_to_sample_mapping"); b = {k: v.to(dev) for k, v in b.items()}
    h = m(**b).last_hidden_state; w = b["attention_mask"][..., None].float(); e = torch.nn.functional.normalize((h*w).sum(1)/w.sum(1), dim=1); n = w.sum((1,2)); return ((e*n[:,None]).sum(0)/n.sum()).cpu().numpy()
q = [emb(s) for s in ("I am so happy today, dancing in the sun", "What a joyful sunny day, let's dance", "I hate you and I want to break everything")]; c = lambda a, b: a@b/np.linalg.norm(a)/np.linalg.norm(b); print("sanity: similar", c(q[0],q[1]).round(2), "different", c(q[0],q[2]).round(2))
d = table(); np.savez("data/features/pmemo_lyrics.npz", ids=d.index.values, full=np.stack([emb(s) for s in d.full]), chorus=np.stack([emb(s) for s in d.chorus]), chorus_words=d.chorus.str.split().str.len().values); print(len(d), "done")
