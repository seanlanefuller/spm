import sys
import math
import random
from collections import defaultdict
import os
import pickle
import argparse

MAX_TOKENS = 256000
MAX_WORD_LEN = 64
MAX_CONTEXT = 1024

class SPM:
    def __init__(self, M, H, max_order, vocab_size):
        self.M = M
        self.H = H
        self.max_order = max_order
        self.locs = [defaultdict(int) for _ in range(M)]
        self.vocab_size = vocab_size
    def hash_tokens(self, ctx, h):
        x = 1469598103934665603 ^ h
        for tid in ctx:
            x ^= tid
            x *= 1099511628211
        return x % self.M
    
    def update(self, ctx, order, token_id):
        ctx_slice = ctx[-order:] if order > 0 else []
        for h in range(self.H):
            idx = self.hash_tokens(ctx_slice, h)
            if self.locs[idx][token_id] < 65535:
                self.locs[idx][token_id] += 1

    def predict(self, ctx):
        probs = [0.0] * self.vocab_size
        total_weight = 0.0
        for order in range(self.max_order + 1):
            ctx_slice = ctx[-order:] if order > 0 else []
            local = [0.0] * self.vocab_size
            local_sum = 0.0
            for h in range(self.H):
                idx = self.hash_tokens(ctx_slice, h)
                for t in range(self.vocab_size):
                    cnt = self.locs[idx].get(t, 0)
                    if cnt > 0:
                        local[t] += cnt
                        local_sum += cnt
            if local_sum > 0:
                w = 0.5 ** (self.max_order - order)
                total_weight += w
                for t in range(self.vocab_size):
                    probs[t] += w * (local[t] / local_sum)
        if total_weight > 0:
            probs = [p / total_weight for p in probs]
        else:
            probs = [1.0 / self.vocab_size] * self.vocab_size
        return probs
    
    def save(self, filename):
        with open(filename, 'wb') as f:
            pickle.dump({
                'M': self.M,
                'H': self.H,
                'max_order': self.max_order,
                'vocab_size': self.vocab_size,
                'locs': [dict(loc) for loc in self.locs]
            }, f)

    @staticmethod
    def load(filename):
        with open(filename, 'rb') as f:
            data = pickle.load(f)
        spm = SPM(data['M'], data['H'], data['max_order'], data['vocab_size'])
        for i, loc_dict in enumerate(data['locs']):
            spm.locs[i] = defaultdict(int, loc_dict)
        del data
        return spm

class TokenDict:
    def __init__(self):
        self.id2word = []
        self.word2id = {}

    def get_id(self, word):
        if word in self.word2id:
            return self.word2id[word]
        if len(self.id2word) >= MAX_TOKENS:
            return -1
        new_id = len(self.id2word)
        self.id2word.append(word)
        self.word2id[word] = new_id
        return new_id

    def save(self, filename):
        with open(filename, 'wb') as f:
            pickle.dump({'id2word': self.id2word}, f)

    @staticmethod
    def load(filename):
        with open(filename, 'rb') as f:
            data = pickle.load(f)
        td = TokenDict()
        td.id2word = data['id2word']
        td.word2id = {w: i for i, w in enumerate(td.id2word)}
        return td

def tokenize_file(filename, token_dict):
    out_tokens = []
    buf = ''
    total_size = os.path.getsize(filename)
    print(f"file: {filename}, size: {total_size}")
    processed = 0
    last_update = -1

    with open(filename, 'r', encoding='utf-8') as f:
        while True:
            c = f.read(1)
            if not c:
                break
            processed += 1

            if c.isalnum() or c in "'-":
                buf += c.lower()
            else:
                if buf:
                    tid = token_dict.get_id(buf)
                    if tid >= 0:
                        out_tokens.append(tid)
                    buf = ''
                if not c.isspace():
                    tid = token_dict.get_id(c)
                    if tid >= 0:
                        out_tokens.append(tid)

            # progress bar update every ~1%
            pct = int(processed * 100 / total_size)
            if pct != last_update:
                sys.stdout.write(f"\rTokenizing {filename}: {pct}%")
                sys.stdout.flush()
                last_update = pct

    if buf:
        tid = token_dict.get_id(buf)
        if tid >= 0:
            out_tokens.append(tid)

    sys.stdout.write("\rTokenizing {}: 100%\n".format(filename))
    sys.stdout.flush()

    return out_tokens

def tokenize_folder(folder, token_dict):
    tokens = []
    for fname in sorted(os.listdir(folder)):
        if fname.endswith('.txt'):
            path = os.path.join(folder, fname)
            print(f"Tokenizing file: {path}")
            tokens.extend(tokenize_file(path, token_dict))
    return tokens

def spm_train(spm, tokens, token_dict):
    total = len(tokens)
    last_pct = -1

    for i in range(spm.max_order, total):
        ctx = tuple(tokens[i - spm.max_order:i])
        nxt = tokens[i]
        spm.update(ctx, nxt, i)

        # progress update
        pct = int((i / total) * 100)
        if pct != last_pct:
            sys.stdout.write(f"\rTraining: {pct}%")
            sys.stdout.flush()
            last_pct = pct

    sys.stdout.write("\rTraining: 100%\n")
    sys.stdout.flush()
    # Sync vocab size
    spm.vocab_size = len(token_dict.id2word)

def spm_generate(spm, token_dict, prompt, n_tokens, k=10, temperature=0.8):
    """
    Generate text using SPM with:
    - top-k sampling
    - temperature scaling
    - proper punctuation spacing
    - capitalization after sentence-ending punctuation
    """
    ctx = []
    generated_words = []
    capitalize_next = True  # Capitalize after .!? 

    # Define punctuation that does not need preceding space
    no_space_before = set(",.;:!?")

    # Process prompt into tokens
    buf = ''
    for c in prompt:
        c = c.lower()
        if c.isalnum() or c in "'-":
            buf += c
        else:
            if buf:
                tid = token_dict.get_id(buf)
                if tid >= 0:
                    ctx.append(tid)
                    word = token_dict.id2word[tid]
                    if capitalize_next:
                        word = word.capitalize()
                        capitalize_next = False
                    generated_words.append(word)
                buf = ''
            if not c.isspace():
                tid = token_dict.get_id(c)
                if tid >= 0:
                    ctx.append(tid)
                    generated_words.append(c)
                    if c in '.!?':
                        capitalize_next = True
            else:
                generated_words.append(' ')

    if buf:
        tid = token_dict.get_id(buf)
        if tid >= 0:
            ctx.append(tid)
            word = token_dict.id2word[tid]
            if capitalize_next:
                word = word.capitalize()
            generated_words.append(word)

    last_pct = -1
    for i in range(n_tokens):
        probs = spm.predict(ctx)

        # Apply temperature
        if temperature != 1.0:
            probs = [p**(1.0/temperature) for p in probs]

        # Top-k sampling
        top_indices = sorted(range(len(probs)), key=lambda t: probs[t], reverse=True)[:k]
        top_probs = [probs[t] for t in top_indices]
        total = sum(top_probs)
        top_probs = [p/total for p in top_probs]  # normalize

        # Sample next token
        r = random.random()
        acc = 0.0
        next_tid = top_indices[0]  # fallback
        for t, p in zip(top_indices, top_probs):
            acc += p
            if r <= acc:
                next_tid = t
                break

        word = token_dict.id2word[next_tid]

        # Capitalize if needed
        if capitalize_next and word.isalpha():
            word = word.capitalize()
            capitalize_next = False

        # Update capitalization after sentence-ending punctuation
        if word in '.!?':
            capitalize_next = True

        # Handle spacing
        if generated_words:
            prev = generated_words[-1]
            if prev not in ' ' and word not in no_space_before:
                generated_words.append(' ')

        generated_words.append(word)

        # Update context
        if len(ctx) < MAX_CONTEXT:
            ctx.append(next_tid)
        else:
            ctx = ctx[1:] + [next_tid]

        # Progress bar
        pct = int(((i + 1) / n_tokens) * 100)
        if pct != last_pct:
            sys.stdout.write(f"\rGenerating: {pct}%")
            sys.stdout.flush()
            last_pct = pct

    sys.stdout.write("\rGenerating: 100%\n")
    sys.stdout.flush()

    # Join into a single string and clean up extra spaces
    response = ''.join(generated_words)
    response = response.replace('  ', ' ')
    print(response)

def train_folder_sequential(folder, spm, token_dict):
    for fname in sorted(os.listdir(folder)):
        if fname.endswith('.txt'):
            path = os.path.join(folder, fname)
            print(f"Tokenizing and training on file: {path}")
            tokens = tokenize_file(path, token_dict)
            print(f"  {len(tokens)} tokens")
            spm_train(spm, tokens, token_dict)

def spm_eval(spm, tokens):
    """Evaluate the model: return cross-entropy (bits/word), perplexity, top-1 acc, top-5 acc."""
    nll = 0.0
    count = 0
    top1 = 0
    top5 = 0

    for i in range(spm.max_order, len(tokens)):
        ctx = tokens[i - spm.max_order:i]
        probs = spm.predict(ctx)
        tid = tokens[i]
        p = probs[tid] if tid < len(probs) else 1e-12
        if p <= 0:
            p = 1e-12
        nll += -math.log2(p)  # log base 2 → bits
        count += 1

        # accuracy checks
        ranked = sorted(range(len(probs)), key=lambda t: probs[t], reverse=True)
        if ranked[0] == tid:
            top1 += 1
        if tid in ranked[:5]:
            top5 += 1

    if count == 0:
        return float("inf"), float("inf"), 0.0, 0.0

    ce = nll / count
    ppl = 2 ** ce
    acc1 = top1 / count
    acc5 = top5 / count
    return ce, ppl, acc1, acc5

def main():
    print("Simple Prediction Machine (SPM)")

    print("Creating argparser")
    parser = argparse.ArgumentParser()
    print("Adding arguments")
    parser.add_argument("-m", type=int, default=500000, help="memory size")
    parser.add_argument("--h", type=int, default=6, help="hash functions")
    parser.add_argument("-order", type=int, default=4, help="max order")
    parser.add_argument("-train", type=str, help="training file")
    parser.add_argument("-eval", type=str, help="evaluation file")
    parser.add_argument("-gen", type=int, help="generate tokens")
    parser.add_argument("-prompt", type=str, default="", help="prompt for generation")
    parser.add_argument("-save", type=str, help="save model file")
    parser.add_argument("-load", type=str, help="load model file")
    args = parser.parse_args()

    token_dict = TokenDict()

    if args.load:
        print(f"Loading model from {args.load}")
        spm = SPM.load(args.load)
        print(f"Model loaded. Vocab size={spm.vocab_size}")
        token_dict = TokenDict.load(args.load + ".dict")
        # Sync vocab size with dictionary
        spm.vocab_size = len(token_dict.id2word)
        print(f"Model loaded. Vocab size={spm.vocab_size}")

    else:
        print("Creating new model.")
        spm = SPM(args.m, args.h, args.order, 0)  # vocab size will be set after training
        print("New model created.")

    if args.train:
        tokens = tokenize_file(args.train, token_dict)
        spm_train(spm, tokens, token_dict)
        print("Training complete.")
        print(f"Vocab size={spm.vocab_size}, Tokens={len(tokens)}")

    if args.eval:
        tokens = tokenize_file(args.eval, token_dict)
        ce, ppl, acc1, acc5 = spm_eval(spm, tokens)
        print(f"Eval on {args.eval} (N={len(tokens)}):")
        print(f"  Cross-entropy: {ce:.4f} bits/word")
        print(f"  Perplexity:    {ppl:.4f}")
        print(f"  Top-1 acc:     {acc1*100:.2f}%")
        print(f"  Top-5 acc:     {acc5*100:.2f}%")

    if args.gen:
        print(f"Generating {args.gen} tokens with prompt: '{args.prompt}'")
        spm_generate(spm, token_dict, args.prompt, args.gen)

    if args.save:
        print(f"Saving model to {args.save} and {args.save}.dict")
        spm.save(args.save)
        token_dict.save(args.save + ".dict")
        print("Model saved.")

if __name__ == "__main__":
    main()

