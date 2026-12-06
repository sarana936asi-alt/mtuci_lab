import os
import urllib.request
import re
import math
import random
import json
from collections import Counter

CORPUS_URL = "https://raw.githubusercontent.com/nevmenandr/word2vec-russian-novels/master/books_before/WarAndPeace.txt"
CORPUS_PATH = os.path.join(os.path.dirname(__file__), "corpus.txt")
ARTIFACTS_DIR = os.path.join(os.path.dirname(__file__), "artifacts")

def download_corpus():
    if not os.path.exists(CORPUS_PATH):
        urllib.request.urlretrieve(CORPUS_URL, CORPUS_PATH)
    with open(CORPUS_PATH, "r", encoding="utf-8") as f:
        return f.read()

def tokenize(text):
    text = text.lower().replace("ё", "е")
    return re.findall(r"[а-я]+(?:-[а-я]+)*", text)

class BigramLanguageModel:
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.vocab = set()
        self.word_counts = None
        self.bigram_counts = None
        self.V = 0

    def fit(self, train_words):
        self.word_counts = Counter(train_words)
        self.bigram_counts = Counter()
        for i in range(len(train_words) - 1):
            self.bigram_counts[(train_words[i], train_words[i+1])] += 1
        
        self.vocab = set(self.word_counts.keys())
        self.V = len(self.vocab)

    def prob(self, v, w):
        c_v = self.word_counts.get(v, 0)
        c_vw = self.bigram_counts.get((v, w), 0)
        return (c_vw + self.alpha) / (c_v + self.alpha * self.V)

    def logprob(self, words):
        total = 0.0
        for i in range(1, len(words)):
            p = self.prob(words[i-1], words[i])
            total += math.log(p)
        return total

    def perplexity(self, words):
        total_logprob = self.logprob(words)
        count = len(words) - 1
        return math.exp(-total_logprob / count)

    def generate(self, start_word, length=30, temperature=1.0, seed=42):
        random.seed(seed)
        if start_word not in self.vocab:
            start_word = random.choice(list(self.vocab))
        
        result = [start_word]
        current = start_word
        candidates = list(self.vocab)
        
        for _ in range(length - 1):
            probs = [self.prob(current, w) for w in candidates]
            if temperature != 1.0:
                probs = [p ** (1.0 / temperature) for p in probs]
            total_p = sum(probs)
            probs = [p / total_p for p in probs]
            next_word = random.choices(candidates, weights=probs, k=1)[0]
            result.append(next_word)
            current = next_word
        return " ".join(result)

if __name__ == "__main__":
    print("Запуск программы...")
    os.makedirs(ARTIFACTS_DIR, exist_ok=True) # Создаем папку artifacts, если ее нет
    
    text = download_corpus()
    words = tokenize(text)
    
    total_words = len(words)
    split_idx = int(total_words * 0.9)
    train_words = words[:split_idx]
    val_words = words[split_idx:]
    
    # 1. Считаем перплексию для трех альфа
    print("Считаем перплексию...")
    perplexities = {}
    for alpha in [1.0, 0.1, 0.01]:
        m = BigramLanguageModel(alpha=alpha)
        m.fit(train_words)
        ppl = m.perplexity(val_words)
        perplexities[str(alpha)] = ppl
        print(f"  Alpha {alpha}: {ppl:.2f}")

    # 2. Правдоподобие связного и перемешанного предложения
    print("Считаем правдоподобие...")
    model_a001 = BigramLanguageModel(alpha=0.01)
    model_a001.fit(train_words)
    
    sentence = val_words[:12] # Берем первые 12 слов из отложенных
    shuffled_sentence = sentence.copy()
    random.seed(123)
    random.shuffle(shuffled_sentence)
    
    logprob_sent = model_a001.logprob(sentence)
    logprob_shuff = model_a001.logprob(shuffled_sentence)
    
    # Считаем пары, которых нет в обучающей части
    unseen_pairs = 0
    for i in range(len(sentence) - 1):
        if model_a001.bigram_counts.get((sentence[i], sentence[i+1]), 0) == 0:
            unseen_pairs += 1

    # 3. Генерация
    print("Генерируем тексты...")
    generations = []
    for temp in [0.5, 1.0, 2.0]:
        for start in ["князь", "она"]:
            txt = model_a001.generate(start, length=30, temperature=temp)
            generations.append({
                "temperature": temp,
                "start": start,
                "text": txt
            })

    # 4. Сохраняем bigram.json
    print("Сохраняем bigram.json...")
    bigram_data = {
        "corpus": "WarAndPeace",
        "words": total_words,
        "train_words": len(train_words),
        "val_words": len(val_words),
        "vocab_size": model_a001.V,
        "top20": [[w, c] for w, c in model_a001.word_counts.most_common(20)],
        "perplexity": perplexities,
        "likelihood": {
            "sentence": sentence,
            "shuffled": shuffled_sentence,
            "alpha": 0.01,
            "logprob_sentence": logprob_sent,
            "logprob_shuffled": logprob_shuff,
            "unseen_pairs_in_sentence": unseen_pairs
        },
        "generation": generations
    }
    
        # ... (твой предыдущий код сохранения bigram.json) ...
    bigram_path = os.path.join(ARTIFACTS_DIR, "bigram.json")
    with open(bigram_path, "w", encoding="utf-8") as f:
        json.dump(bigram_data, f, ensure_ascii=False, indent=2)
        
    print("Готово! Файл bigram.json сохранен в папку artifacts.")

    # ==========================================
    # НОВАЯ ЧАСТЬ: ОБУЧЕНИЕ BPE-ТОКЕНИЗАТОРА
    # ==========================================
    import sys
    print("\nЗапускаем обучение BPE...")
    
    # Проверяем флаг --fast
    fast_mode = "--fast" in sys.argv
    num_merges = 200 if fast_mode else 1500
    print(f"Режим: {'Fast' if fast_mode else 'Full'}. Количество слияний: {num_merges}")

    # 1. Считаем частоты слов во ВСЕМ корпусе
    word_freqs = Counter(words)
    
    # Берем только слова с частотой >= 2, чтобы не тормозило
    vocab_for_bpe = {w: c for w, c in word_freqs.items() if c >= 2}

    # Превращаем слова в списки символов с маркером конца слова
    def word_to_chars(word):
        return list(word) + ["</w>"]

    # Создаем рабочую структуру для BPE: список списков символов + частоты
    bpe_vocab = []
import os
import urllib.request
import re
import math
import random
import json
from collections import Counter
import sys

CORPUS_URL = "https://raw.githubusercontent.com/nevmenandr/word2vec-russian-novels/master/books_before/WarAndPeace.txt"
CORPUS_PATH = os.path.join(os.path.dirname(__file__), "corpus.txt")
ARTIFACTS_DIR = os.path.join(os.path.dirname(__file__), "artifacts")

def download_corpus():
    if not os.path.exists(CORPUS_PATH):
        urllib.request.urlretrieve(CORPUS_URL, CORPUS_PATH)
    with open(CORPUS_PATH, "r", encoding="utf-8") as f:
        return f.read()

def tokenize(text):
    text = text.lower().replace("ё", "е")
    return re.findall(r"[а-я]+(?:-[а-я]+)*", text)

class BigramLanguageModel:
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.vocab = set()
        self.word_counts = None
        self.bigram_counts = None
        self.V = 0

    def fit(self, train_words):
        self.word_counts = Counter(train_words)
        self.bigram_counts = Counter()
        for i in range(len(train_words) - 1):
            self.bigram_counts[(train_words[i], train_words[i+1])] += 1
        
        self.vocab = set(self.word_counts.keys())
        self.V = len(self.vocab)

    def prob(self, v, w):
        c_v = self.word_counts.get(v, 0)
        c_vw = self.bigram_counts.get((v, w), 0)
        return (c_vw + self.alpha) / (c_v + self.alpha * self.V)

    def logprob(self, words):
        total = 0.0
        for i in range(1, len(words)):
            p = self.prob(words[i-1], words[i])
            total += math.log(p)
        return total

    def perplexity(self, words):
        total_logprob = self.logprob(words)
        count = len(words) - 1
        return math.exp(-total_logprob / count)

    def generate(self, start_word, length=30, temperature=1.0, seed=42):
        random.seed(seed)
        if start_word not in self.vocab:
            start_word = random.choice(list(self.vocab))
        
        result = [start_word]
        current = start_word
        candidates = list(self.vocab)
        
        for _ in range(length - 1):
            probs = [self.prob(current, w) for w in candidates]
            if temperature != 1.0:
                probs = [p ** (1.0 / temperature) for p in probs]
            total_p = sum(probs)
            probs = [p / total_p for p in probs]
            next_word = random.choices(candidates, weights=probs, k=1)[0]
            result.append(next_word)
            current = next_word
        return " ".join(result)

if __name__ == "__main__":
    print("Запуск программы...")
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    
    text = download_corpus()
    words = tokenize(text)
    
    total_words = len(words)
    split_idx = int(total_words * 0.9)
    train_words = words[:split_idx]
    val_words = words[split_idx:]
    
    # 1. Считаем перплексию для трех альфа (ИСПРАВЛЕНО ЗДЕСЬ!)
    print("Считаем перплексию...")
    perplexities = {}
    for alpha_str, alpha in [("1", 1.0), ("0.1", 0.1), ("0.01", 0.01)]:
        m = BigramLanguageModel(alpha=alpha)
        m.fit(train_words)
        ppl = m.perplexity(val_words)
        perplexities[alpha_str] = ppl
        print(f"  Alpha {alpha_str}: {ppl:.2f}")

    # 2. Правдоподобие связного и перемешанного предложения
    print("Считаем правдоподобие...")
    model_a001 = BigramLanguageModel(alpha=0.01)
    model_a001.fit(train_words)
    
    sentence = val_words[:12]
    shuffled_sentence = sentence.copy()
    random.seed(123)
    random.shuffle(shuffled_sentence)
    
    logprob_sent = model_a001.logprob(sentence)
    logprob_shuff = model_a001.logprob(shuffled_sentence)
    
    unseen_pairs = 0
    for i in range(len(sentence) - 1):
        if model_a001.bigram_counts.get((sentence[i], sentence[i+1]), 0) == 0:
            unseen_pairs += 1

    # 3. Генерация
    print("Генерируем тексты...")
    generations = []
    for temp in [0.5, 1.0, 2.0]:
        for start in ["князь", "она"]:
            txt = model_a001.generate(start, length=30, temperature=temp)
            generations.append({
                "temperature": temp,
                "start": start,
                "text": txt
            })

    # 4. Сохраняем bigram.json
    print("Сохраняем bigram.json...")
    bigram_data = {
        "corpus": "WarAndPeace",
        "words": total_words,
        "train_words": len(train_words),
        "val_words": len(val_words),
        "vocab_size": model_a001.V,
        "top20": [[w, c] for w, c in model_a001.word_counts.most_common(20)],
        "perplexity": perplexities,
        "likelihood": {
            "sentence": sentence,
            "shuffled": shuffled_sentence,
            "alpha": 0.01,
            "logprob_sentence": logprob_sent,
            "logprob_shuffled": logprob_shuff,
            "unseen_pairs_in_sentence": unseen_pairs
        },
        "generation": generations
    }
    
    bigram_path = os.path.join(ARTIFACTS_DIR, "bigram.json")
    with open(bigram_path, "w", encoding="utf-8") as f:
        json.dump(bigram_data, f, ensure_ascii=False, indent=2)
        
    print("Готово! Файл bigram.json сохранен в папку artifacts.")

    # ==========================================
    # НОВАЯ ЧАСТЬ: ОБУЧЕНИЕ BPE-ТОКЕНИЗАТОРА
    # ==========================================
    print("\nЗапускаем обучение BPE...")
    
    fast_mode = "--fast" in sys.argv
    num_merges = 200 if fast_mode else 1500
    print(f"Режим: {'Fast' if fast_mode else 'Full'}. Количество слияний: {num_merges}")

    word_freqs = Counter(words)
    vocab_for_bpe = {w: c for w, c in word_freqs.items() if c >= 2}

    def word_to_chars(word):
        return list(word) + ["</w>"]

    bpe_vocab = []
    for w, freq in vocab_for_bpe.items():
        bpe_vocab.append((word_to_chars(w), freq))

    merges = []
    
    for i in range(num_merges):
        if i % 100 == 0 and i > 0:
            print(f"  Слияние {i} из {num_merges}...")
            
        pair_counts = Counter()
        for symbols, freq in bpe_vocab:
            for j in range(len(symbols) - 1):
                pair = (symbols[j], symbols[j+1])
                pair_counts[pair] += freq

        if not pair_counts:
            break

        best_pair = max(pair_counts, key=pair_counts.get)
        merges.append(best_pair)

        new_vocab = []
        for symbols, freq in bpe_vocab:
            new_symbols = []
            j = 0
            while j < len(symbols):
                if j < len(symbols) - 1 and symbols[j] == best_pair[0] and symbols[j+1] == best_pair[1]:
                    new_symbols.append(best_pair[0] + best_pair[1])
                    j += 2
                else:
                    new_symbols.append(symbols[j])
                    j += 1
            new_vocab.append((new_symbols, freq))
        bpe_vocab = new_vocab

    print("Обучение BPE завершено.")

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

    print("Считаем статистику BPE...")
    total_chars = sum(len(w) for w in words)
    total_tokens_bpe = 0
    
    unique_tokens = set()
    for w, freq in word_freqs.items():
        tokens = apply_bpe(w, merges)
        unique_tokens.update(tokens)
        total_tokens_bpe += len(tokens) * freq

    tokens_per_word = total_tokens_bpe / total_words
    compression = total_chars / total_tokens_bpe

    examples = {}
    for test_word in ["наполеон", "сказала", "неудовольствие"]:
        examples[test_word] = apply_bpe(test_word, merges)

    print("Сохраняем bpe.json...")
    bpe_data = {
        "num_merges": len(merges),
        "vocab_size": len(unique_tokens),
        "merges": merges,
        "stats": {
            "chars": total_chars,
            "words": total_words,
            "tokens_bpe": total_tokens_bpe,
            "tokens_per_word": tokens_per_word,
            "compression_vs_chars": compression
        },
        "examples": examples
    }

    bpe_path = os.path.join(ARTIFACTS_DIR, "bpe.json")
    with open(bpe_path, "w", encoding="utf-8") as f:
        json.dump(bpe_data, f, ensure_ascii=False, indent=2)

    print("Готово! Файл bpe.json сохранен в папку artifacts.")
    print(f"Пример разбиения 'наполеон': {examples['наполеон']}")