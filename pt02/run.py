import os
import urllib.request
import re
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import time
import random
import csv
import sys
from collections import Counter

# --- НАСТРОЙКИ ---
CORPUS_URL = "https://raw.githubusercontent.com/nevmenandr/word2vec-russian-novels/master/books_before/WarAndPeace.txt"
CORPUS_PATH = os.path.join(os.path.dirname(__file__), "corpus.txt")
BPE_PATH = os.path.join(os.path.dirname(__file__), "..", "pt01", "artifacts", "bpe.json")
ARTIFACTS_DIR = os.path.join(os.path.dirname(__file__), "artifacts")

SEED = 42
torch.manual_seed(SEED)
random.seed(SEED)

def download_corpus():
    if not os.path.exists(CORPUS_PATH):
        urllib.request.urlretrieve(CORPUS_URL, CORPUS_PATH)
    with open(CORPUS_PATH, "r", encoding="utf-8") as f:
        return f.read()

def tokenize(text):
    text = text.lower().replace("ё", "е")
    return re.findall(r"[а-я]+(?:-[а-я]+)*", text)

def word_to_chars(word):
    return list(word) + ["</w>"]

def apply_bpe(word, merges_list):
    symbols = word_to_chars(word)
    for a, b in merges_list:
        new_symbols = []
        i = 0
        while i < len(symbols):
            if i < len(symbols) - 1 and symbols[i] == a and symbols[i+1] == b:
                new_symbols.append(a + b)
                i += 2
            else:
                new_symbols.append(symbols[i])
                i += 1
        symbols = new_symbols
    return symbols

def prepare_data():
    with open(BPE_PATH, "r", encoding="utf-8") as f:
        bpe_data = json.load(f)
    merges = bpe_data["merges"]
    text = download_corpus()
    words = tokenize(text)
    
    all_token_strings = []
    for w in words:
        all_token_strings.extend(apply_bpe(w, merges))

    unique_tokens = sorted(list(set(all_token_strings)))
    vocab_size = len(unique_tokens)
    token_to_id = {t: i for i, t in enumerate(unique_tokens)}
    id_to_token = {i: t for i, t in enumerate(unique_tokens)}
    
    all_ids = [token_to_id[t] for t in all_token_strings]

    split_token_idx = int(len(all_ids) * 0.9)
    train_ids = all_ids[:split_token_idx]
    val_ids = all_ids[split_token_idx:]

    return train_ids, val_ids, vocab_size, token_to_id, id_to_token, words, merges

# --- МОДЕЛЬ ---
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.d_model, self.n_heads, self.d_k = d_model, n_heads, d_model // n_heads
        self.Wq, self.Wk, self.Wv = nn.Linear(d_model, d_model), nn.Linear(d_model, d_model), nn.Linear(d_model, d_model)
        self.out = nn.Linear(d_model, d_model)
    def forward(self, x, mask=None):
        batch_size, seq_len, _ = x.shape
        q = self.Wq(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        k = self.Wk(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        v = self.Wv(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None: scores = scores.masked_fill(mask == 0, float('-inf'))
        context = torch.matmul(F.softmax(scores, dim=-1), v)
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        return self.out(context)

class DecoderBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff):
        super().__init__()
        self.attn, self.norm1 = MultiHeadAttention(d_model, n_heads), nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Linear(d_ff, d_model))
        self.norm2 = nn.LayerNorm(d_model)
    def forward(self, x, mask=None):
        x = x + self.attn(self.norm1(x), mask)
        x = x + self.ffn(self.norm2(x))
        return x

class TinyTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=128, n_layers=4, n_heads=4, d_ff=512, context=128):
        super().__init__()
        self.context = context
        self.token_emb, self.pos_emb = nn.Embedding(vocab_size, d_model), nn.Embedding(context, d_model)
        self.blocks = nn.ModuleList([DecoderBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.norm, self.lm_head = nn.LayerNorm(d_model), nn.Linear(d_model, vocab_size)
    def forward(self, x):
        batch_size, seq_len = x.shape
        mask = torch.tril(torch.ones(seq_len, seq_len)).to(x.device)
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0)
        x = self.token_emb(x) + self.pos_emb(positions)
        for block in self.blocks: x = block(x, mask)
        return self.lm_head(self.norm(x))

# --- ФУНКЦИИ ---
def get_batch(data, batch_size, context, device):
    ix = torch.randint(len(data) - context, (batch_size,))
    x = torch.stack([torch.tensor(data[i:i+context]) for i in ix])
    y = torch.stack([torch.tensor(data[i+1:i+context+1]) for i in ix])
    return x.to(device), y.to(device)

def decode_tokens(ids, id_to_token):
    text = ""
    for i in ids:
        token = id_to_token[i]
        if token.endswith("</w>"): text += token[:-4] + " "
        else: text += token
    return text.strip()

def generate(model, prompt, token_to_id, id_to_token, max_new_tokens, temperature=1.0, top_p=None, device='cpu'):
    model.eval()
    tokens = []
    for word in prompt.split():
        tokens.extend([t for t in word] + ["</w>"])
    ids = [token_to_id.get(t, 0) for t in tokens]
    x = torch.tensor([ids], dtype=torch.long).to(device)
    
    new_ids = []
    with torch.no_grad():
        for _ in range(max_new_tokens):
            x_cond = x[:, -model.context:]
            logits = model(x_cond)[:, -1, :]
            
            if temperature == 0:
                next_id = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                probs = F.softmax(logits, dim=-1)
                
                if top_p is not None:
                    sorted_probs, sorted_indices = torch.sort(probs, descending=True)
                    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = 0
                    indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                    probs = probs.masked_fill(indices_to_remove, 0.0)
                    probs = probs / probs.sum(dim=-1, keepdim=True)
                
                next_id = torch.multinomial(probs, num_samples=1)
                
            x = torch.cat((x, next_id), dim=1)
            new_ids.append(next_id.item())
            
    model.train()
    return decode_tokens(new_ids, id_to_token), new_ids

def find_loop(ids):
    seen = set()
    for i in range(len(ids) - 3):
        quad = tuple(ids[i:i+4])
        if quad in seen: return i
        seen.add(quad)
    return None

class BigramModel:
    def __init__(self, alpha=0.01):
        self.alpha = alpha
        self.vocab = set()
    def fit(self, words):
        self.word_counts = Counter(words)
        self.bigram_counts = Counter((words[i], words[i+1]) for i in range(len(words)-1))
        self.vocab = set(self.word_counts.keys())
        self.V = len(self.vocab)
    def prob(self, v, w):
        return (self.bigram_counts.get((v, w), 0) + self.alpha) / (self.word_counts.get(v, 0) + self.alpha * self.V)

# --- ОСНОВНОЙ БЛОК ---
if __name__ == "__main__":
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    fast_mode = "--fast" in sys.argv
    steps = 200 if fast_mode else 2000
    batch_size = 16 if fast_mode else 32
    log_interval = 25 if fast_mode else 100
    # ИСПРАВЛЕНО ЗДЕСЬ: последний элемент теперь steps, а не steps-1
    sample_steps = [0, 50, 100, steps] if fast_mode else [0, 100, 500, steps]
    
    train_data, val_data, vocab_size, t2i, i2t, all_words, merges = prepare_data()
    model = TinyTransformer(vocab_size).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    val_x, val_y = get_batch(val_data, 20, 128, device)
    history, samples = [], []
    prompt = "князь андрей"
    
    print(f"--- ОБУЧЕНИЕ ({'FAST' if fast_mode else 'FULL'}) ---")
    start_time = time.time()
    
    # ИСПРАВЛЕНО ЗДЕСЬ: цикл теперь идет до steps + 1, чтобы последний шаг был ровно steps
    for step in range(steps + 1):
        if step % log_interval == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                # Считаем лосс на случайном куске train и на фиксированном val
                tx, ty = get_batch(train_data, batch_size, 128, device)
                train_loss = F.cross_entropy(model(tx).view(-1, vocab_size), ty.view(-1)).item()
                val_loss = F.cross_entropy(model(val_x).view(-1, vocab_size), val_y.view(-1)).item()
                
            print(f"Шаг {step:4d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
            history.append([step, train_loss, val_loss])
            
            if step in sample_steps:
                txt, _ = generate(model, prompt, t2i, i2t, 60, 0.8, device=device)
                samples.append({"step": step, "text": txt})
                print(f"  [Образец] {txt[:50]}...")
            model.train()
            
        # Делаем шаг обучения, только если это не финальный "оценочный" шаг
        if step < steps:
            x, y = get_batch(train_data, batch_size, 128, device)
            loss = F.cross_entropy(model(x).view(-1, vocab_size), y.view(-1))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    end_time = time.time()
    train_minutes = (end_time - start_time) / 60
    print(f"Время обучения: {train_minutes:.2f} мин.")
    
    # Перезаписываем конфиг уже с реальным временем обучения
    config = {"vocab_size": vocab_size, "d_model": 128, "n_layers": 4, "n_heads": 4, "d_ff": 512, "context": 128, 
              "n_params": n_params, "steps": steps, "batch": batch_size, "lr": 1e-3, "seed": SEED, 
              "train_tokens": len(train_data), "val_tokens": len(val_data), "bpe_merges": 1500, "device": str(device),
              "train_minutes": round(train_minutes, 2)}
    with open(os.path.join(ARTIFACTS_DIR, "tiny_config.json"), "w", encoding="utf-8") as f: json.dump(config, f, indent=2)
    
    with open(os.path.join(ARTIFACTS_DIR, "train_curve.csv"), "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["step", "train_loss", "val_loss"]] + history)
    with open(os.path.join(ARTIFACTS_DIR, "samples.json"), "w", encoding="utf-8") as f:
        json.dump({"prompt": prompt, "temperature": 0.8, "samples": samples}, f, ensure_ascii=False, indent=2)
        
    # --- ГЕНЕРАЦИЯ И СРАВНЕНИЕ ---
    print("\n--- ГЕНЕРАЦИЯ ТЕКСТА ---")
    max_new = 40 if fast_mode else 80
    runs = []
    
    txt, ids = generate(model, prompt, t2i, i2t, max_new, temperature=0, device=device)
    runs.append({"name": "greedy", "temperature": 0, "top_p": None, "text": txt, "ids": ids, "n_tokens": len(ids), "loop_start": find_loop(ids)})
    print(f"Greedy: {txt}")
    
    txt, ids = generate(model, prompt, t2i, i2t, max_new, temperature=0.7, device=device)
    runs.append({"name": "t0.7", "temperature": 0.7, "top_p": None, "text": txt, "ids": ids, "n_tokens": len(ids)})
    print(f"T=0.7: {txt}")
    
    txt, ids = generate(model, prompt, t2i, i2t, max_new, temperature=1.5, device=device)
    runs.append({"name": "t1.5", "temperature": 1.5, "top_p": None, "text": txt, "ids": ids, "n_tokens": len(ids)})
    print(f"T=1.5: {txt}")
    
    txt, ids = generate(model, prompt, t2i, i2t, max_new, temperature=1.0, top_p=0.9, device=device)
    runs.append({"name": "top_p0.9", "temperature": 1.0, "top_p": 0.9, "text": txt, "ids": ids, "n_tokens": len(ids)})
    print(f"Top-p 0.9: {txt}")
    
    with open(os.path.join(ARTIFACTS_DIR, "generation.json"), "w", encoding="utf-8") as f:
        json.dump({"model": "tiny", "prompt": prompt, "max_new_tokens": max_new, "runs": runs}, f, ensure_ascii=False, indent=2)

    # --- СРАВНЕНИЕ С БИГРАММАМИ ---
    print("\n--- СРАВНЕНИЕ С БИГРАММАМИ ---")
    eval_words = all_words[int(len(all_words)*0.9):][:300 if fast_mode else 2000]
    
    bg_model = BigramModel(alpha=0.01)
    bg_model.fit(all_words[:int(len(all_words)*0.9)])
    bg_nats = 0
    for i in range(1, len(eval_words)):
        bg_nats -= math.log(bg_model.prob(eval_words[i-1], eval_words[i]))
        
    tokens = []
    for w in eval_words: tokens.extend(apply_bpe(w, merges))
    ids = [t2i[t] for t in tokens]
    
    tf_nats = 0
    model.eval()
    with torch.no_grad():
        for i in range(0, len(ids)-128, 128):
            x = torch.tensor([ids[i:i+128]]).to(device)
            y = torch.tensor([ids[i+1:i+129]]).to(device)
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, vocab_size), y.view(-1), reduction='sum')
            tf_nats += loss.item()
            
    eval_data = {
        "words": len(eval_words),
        "bigram": {"tokens": len(eval_words), "nats_total": bg_nats, "nats_per_word": bg_nats/len(eval_words), "ppl_per_word": math.exp(bg_nats/len(eval_words)), "alpha": 0.01},
        "tiny": {"tokens": len(ids), "nats_total": tf_nats, "nats_per_word": tf_nats/len(eval_words), "ppl_per_word": math.exp(tf_nats/len(eval_words))}
    }
    with open(os.path.join(ARTIFACTS_DIR, "eval.json"), "w", encoding="utf-8") as f:
        json.dump(eval_data, f, ensure_ascii=False, indent=2)
        
    print("Все файлы сохранены в artifacts/")