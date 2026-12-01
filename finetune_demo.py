# %% [markdown]
# # Three fine-tunes of one open-weight base model
#
# In 2022 I fine-tuned GPT-3 on about 15,000 poems from the
# [Poetry Foundation](https://www.poetryfoundation.org) through OpenAI's fine-tuning API.
# This notebook repeats that with open tools, and then uses the same code twice more:
#
# | | Data | What the model learns |
# |---|---|---|
# | **1. Poems** | 13,000 Poetry Foundation poems | title + author → a poem |
# | **2. Chat** | [Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k): 15,000 instructions with answers written by people | to answer a `user` turn and stop |
# | **3. Tools** | [Hermes function calling](https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1): 7,000 conversations with tool calls | to write a `<tool_call>` when a tool would help |
#
# * **Model:** [Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B), a *base* model (pre-trained only,
#   no instruction tuning), with open weights under the Apache 2.0 license.
# * **Fine-tuning:** [LoRA](https://arxiv.org/abs/2106.09685) with Hugging Face `transformers` and `peft`.
#   The training loop is written out in plain PyTorch so that every step is visible.
#
# The one idea: **every training example is one string, cut into spans. Some spans are context.
# The loss is counted only on the spans the model should learn to write.**
# The three fine-tunes differ only in the data and in where those spans are.
#
# It runs on a Mac with Apple silicon or on a Colab GPU.

# %%
# SETUP_CELL

# %%
import csv, json, math, os, random, re, sys, time
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
DATA = HERE / "data"
ADAPTERS = Path(os.environ.get("DEMO_ADAPTERS", HERE / "adapters"))
MODEL = os.environ.get("DEMO_MODEL", "Qwen/Qwen2.5-1.5B")

if torch.cuda.is_available():      # 16-bit weights: bfloat16 where the GPU supports it, float16 on older ones
    DEVICE, DTYPE = "cuda", (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
elif torch.backends.mps.is_available():
    DEVICE, DTYPE = "mps", torch.bfloat16
else:
    DEVICE, DTYPE = "cpu", torch.float32
print(f"model: {MODEL}   device: {DEVICE}", flush=True)


def load_tokenizer():
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_base(model=None, dtype=None):
    return AutoModelForCausalLM.from_pretrained(model or MODEL, dtype=dtype or DTYPE).to(DEVICE)


def forward(model, ids, mask, labels):
    """One forward pass. On an NVIDIA GPU the arithmetic runs in 16 bits while trained weights stay in 32."""
    with torch.autocast("cuda", dtype=DTYPE, enabled=(DEVICE == "cuda")):
        return model(input_ids=ids, attention_mask=mask, labels=labels).loss


# %% [markdown]
# ## The shared machinery
#
# An example is a list of spans: `(text, learn)`. `learn=False` spans are context the model reads.
# `learn=True` spans are what it is trained to write. Label `-100` tells PyTorch's cross-entropy to skip a position.

# %%
def encode(tok, spans, max_tokens):
    """Token ids and labels for one example. Labels are -100 on context spans."""
    ids, labels = [], []
    for text, learn in spans:
        t = tok(text)["input_ids"]
        ids += t
        labels += t if learn else [-100] * len(t)
    return ids[:max_tokens], labels[:max_tokens]


def show_example(tok, spans, max_tokens=10**6):
    """Print an example with [[double brackets]] around the context spans."""
    ids, labels = encode(tok, spans, max_tokens)
    out, i = "", 0
    while i < len(ids):
        j = i
        while j < len(ids) and (labels[j] == -100) == (labels[i] == -100):
            j += 1
        piece = tok.decode(ids[i:j])
        out += f"[[{piece}]]" if labels[i] == -100 else piece
        i = j
    n = sum(1 for x in labels if x != -100)
    print(out)
    print(f"\n{len(ids)} tokens: {len(ids) - n} context (in [[brackets]]), {n} trained on")


def batches(tok, examples, batch_size, max_tokens, seed=None):
    """Yield padded (input_ids, attention_mask, labels) tensors. `examples` is a list of span lists."""
    order = list(range(len(examples)))
    if seed is not None:
        random.Random(seed).shuffle(order)
    for i in range(0, len(order), batch_size):
        enc = [encode(tok, examples[j], max_tokens) for j in order[i:i + batch_size]]
        width = max(len(ids) for ids, _ in enc)
        ids = torch.full((len(enc), width), tok.pad_token_id)
        labels = torch.full((len(enc), width), -100)
        mask = torch.zeros((len(enc), width), dtype=torch.long)
        for k, (a, b) in enumerate(enc):
            ids[k, :len(a)] = torch.tensor(a)
            labels[k, :len(b)] = torch.tensor(b)
            mask[k, :len(a)] = 1
        yield ids.to(DEVICE), mask.to(DEVICE), labels.to(DEVICE)


@torch.no_grad()
def validation_loss(model, tok, valid, max_tokens, batch_size=8):
    """Average loss per trained-on token over held-out examples (lower is better)."""
    model.eval()
    total, count = 0.0, 0
    for ids, mask, labels in batches(tok, valid, batch_size, max_tokens):
        n = (labels != -100).sum().item()
        if n:
            total += forward(model, ids, mask, labels).item() * n
            count += n
    model.train()
    return total / count


# %% [markdown]
# ### LoRA
#
# Full fine-tuning would update all 1.5 billion weights. LoRA freezes them and adds a pair of small
# matrices next to each weight matrix, `W + B·A`, where `A` and `B` have rank 16. Only `A` and `B` are trained,
# which is about 1% of the parameters, and the saved adapter is a file of about 70 MB.

# %%
MARKERS = ["<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>"]


def add_lora(model, rank=16, marker_ids=None):
    """Add a LoRA adapter. marker_ids: token ids whose embedding rows are trained as well.
    In the base model the rows for the chat and tool markers were never trained and are identical to each other,
    so an adapter that leaves them frozen learns when to stop but cannot say which marker to write."""
    extra = dict(trainable_token_indices={"embed_tokens": list(marker_ids)}, ensure_weight_tying=True) if marker_ids else {}
    config = LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.05, task_type="CAUSAL_LM",
                        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], **extra)
    model = get_peft_model(model, config)
    if DEVICE == "cuda":
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()      # small updates get rounded away in 16 bits
    model.print_trainable_parameters()
    return model


def plot_loss(*runs):
    """Loss curves. Each run is (label, log) with the log that train() returned or saved."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(runs), figsize=(6.5 * len(runs), 4), squeeze=False)
    for ax, (label, log) in zip(axes[0], runs):
        tr = [(r["step"], r["train_loss"]) for r in log if "train_loss" in r]
        va = [(r["step"], r["valid_loss"]) for r in log if "valid_loss" in r]
        ax.plot(*zip(*tr), color="#bbb", lw=1, label="training loss (each point: 10 batches)")
        if va:
            ax.plot(*zip(*va), color="#7b2d8e", lw=2.5, marker="o", ms=4, label="held-out loss")
        ax.set(title=label, xlabel="training step", ylabel="loss (nats per token)")
        ax.legend()
    plt.tight_layout()
    plt.show()


def load_log(name):
    return json.loads((ADAPTERS / name / "training_log.json").read_text())


def save(model, folder):
    """Save an adapter (small), or a fully fine-tuned model in 16 bits (half the size of the 32-bit training copy)."""
    if isinstance(model, PeftModel):
        model.save_pretrained(folder)
    else:
        model.save_pretrained(folder, state_dict={k: v.to(torch.bfloat16) for k, v in model.state_dict().items()})


def load_finetuned(name):
    """A saved fine-tune: the base model with a LoRA adapter on top, or a fully fine-tuned model."""
    folder = ADAPTERS / name
    if not (folder / "adapter_config.json").exists():
        return load_base(folder).eval()                      # a full fine-tune is a whole model
    base = json.loads((folder / "adapter_config.json").read_text())["base_model_name_or_path"]
    return PeftModel.from_pretrained(load_base(base), folder).eval()


# %% [markdown]
# ### The training loop
#
# The same loop as pre-training: predict the next token, measure cross-entropy, step downhill.
# The differences are the data, the learning rate, and which weights move (only the adapter).

# %%
def train(model, tok, train_set, valid, name, steps, max_tokens, batch_size=8, lr=2e-4, log_every=10, eval_every=0, checkpoints=()):
    """Fine-tune. Every `eval_every` steps, measure the loss on held-out examples.
    At each step listed in `checkpoints`, save a copy of the weights as they are at that moment."""
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    warmup = max(1, steps // 20)
    schedule = lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps)))
    model.train()
    log, step, epoch, t0, recent = [], 0, 0, time.time(), []
    if eval_every:
        log.append({"step": 0, "valid_loss": validation_loss(model, tok, valid, max_tokens), "minutes": 0.0})
    while step < steps:
        for ids, mask, labels in batches(tok, train_set, batch_size, max_tokens, seed=epoch):
            for g in opt.param_groups:
                g["lr"] = lr * schedule(step)
            loss = forward(model, ids, mask, labels)                                   # forward pass + cross-entropy
            loss.backward()                                                            # gradients
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()                                                                 # move the adapter weights
            opt.zero_grad()
            step += 1
            if DEVICE == "mps" and step % 5 == 0:
                torch.mps.empty_cache()      # batches vary in length; without this the Mac's GPU cache keeps growing
            recent.append(loss.item())
            if step % log_every == 0 or step == steps:
                row = {"step": step, "train_loss": sum(recent) / len(recent), "minutes": (time.time() - t0) / 60}
                recent = []
                if eval_every and (step % eval_every == 0 or step == steps):
                    row["valid_loss"] = validation_loss(model, tok, valid, max_tokens)
                    save(model, ADAPTERS / name)      # so a stopped run is still usable
                    (ADAPTERS / name / "training_log.json").write_text(json.dumps(log + [row], indent=1))
                log.append(row)
                print(f"step {step:5d}/{steps}   train loss {row['train_loss']:.3f}"
                      + (f"   held-out loss {row['valid_loss']:.3f}" if "valid_loss" in row else "")
                      + f"   {row['minutes']:.1f} min", flush=True)
            if step in checkpoints:
                save(model, ADAPTERS / name / f"checkpoint-{step}")      # a checkpoint: the weights at this step
            if step >= steps:
                break
        epoch += 1
    out = ADAPTERS / name
    save(model, out)
    (out / "training_log.json").write_text(json.dumps(log, indent=1))
    print(f"saved adapter to {out}", flush=True)
    return log


# %% [markdown]
# ### Generation
#
# Type the context and let the model continue, one sampled token at a time, until it writes a stop token.

# %%
@torch.no_grad()
def complete(model, tok, prompt, max_new_tokens=220, temperature=0.8, top_p=0.95, stop=("<|endoftext|>", "<|im_end|>"),
             seed=None, stream=True, show_prompt=True):
    if seed is not None:
        torch.manual_seed(seed)
    inputs = tok(prompt, return_tensors="pt").to(DEVICE)
    if stream and show_prompt:
        print(prompt, end="", flush=True)
    model.eval()
    sample = dict(do_sample=True, temperature=temperature, top_p=top_p) if temperature > 0 else dict(do_sample=False)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, repetition_penalty=1.1, pad_token_id=tok.pad_token_id,
                         eos_token_id=[tok.convert_tokens_to_ids(s) for s in stop],
                         streamer=TextStreamer(tok, skip_prompt=True, skip_special_tokens=True) if stream else None, **sample)
    return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


# %% [markdown]
# ## 1. Poems
#
# Each example is a header (title, author, themes) and then the poem. The header is context and the poem is trained on.
# This is the prompt/completion format that GPT-3's fine-tuning API used.

# %%
def poem_header(title, author="", themes=""):
    s = f"Title: {title.strip()}\n"
    if author.strip():
        s += f"Author: {author.strip()}\n"
    if themes.strip():
        s += f"Themes: {themes.strip()}\n"
    return s + "Poem:\n\n"


def load_poems(max_chars=2000, seed=0):
    csv.field_size_limit(10**9)
    rng, examples = random.Random(seed), []
    with open(DATA / "poetry_foundation.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            text = "\n".join(line.rstrip() for line in row["Content"].strip().splitlines())
            if 40 <= len(text) <= max_chars and row["Title"].strip():
                # Leave the themes line out half the time, so the model works with or without it.
                themes = row["Tags"] if rng.random() < 0.5 else ""
                head = poem_header(" ".join(row["Title"].split()), " ".join(row["Author"].split()), themes)
                examples.append([(head, False), (text + "<|endoftext|>", True)])
    return examples


# %% [markdown]
# ## 2. Chat: instruction following with role markers
#
# A chat is one string. Qwen's template (ChatML) marks each turn with `<|im_start|>role` and `<|im_end|>`.
# The user's turn is context. The assistant's turn, including its closing `<|im_end|>`, is trained on.
# That closing token is how the model learns to stop.

# %%
def turn(role, text):
    return f"<|im_start|>{role}\n{text}<|im_end|>\n"


def chat_prompt(messages):
    """The string for a list of (role, text) turns, ending where the assistant should start writing."""
    return "".join(turn(r, t) for r, t in messages) + "<|im_start|>assistant\n"


def load_dolly(max_chars=3000):
    examples = []
    with open(DATA / "dolly" / "databricks-dolly-15k.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            user = r["instruction"].strip() + ("\n\n" + r["context"].strip() if r["context"].strip() else "")
            if len(user) + len(r["response"]) <= max_chars and r["response"].strip():
                examples.append([(chat_prompt([("user", user)]), False), (r["response"].strip() + "<|im_end|>", True)])
    return examples


# %% [markdown]
# ## 3. Tools
#
# The system turn lists the tools as JSON. When a tool would help, the assistant's turn is a
# `<tool_call>` with a function name and arguments. Our code runs the function and appends the result as a
# `tool` turn. The assistant then answers. Every assistant turn is trained on, and everything else is context.

# %%
TOOL_SYSTEM = ("You are a function calling AI model. You are provided with function signatures within <tools></tools> XML tags. "
               "You may call one or more functions to assist with the user query. Don't make assumptions about what values to plug "
               "into functions. For each function call return a json object with function name and arguments within "
               "<tool_call></tool_call> XML tags.\n<tools>\n{tools}\n</tools>")
ROLES = {"system": "system", "human": "user", "gpt": "assistant", "tool": "tool"}


def load_tools(max_chars=4000):
    examples = []
    for name in ("glaive-function-calling-5k.json", "func-calling.json"):
        for conv in json.loads((DATA / "hermes" / name).read_text(encoding="utf-8")):
            turns = conv["conversations"]
            if turns[0]["from"] != "system" or "<tools>" not in turns[0]["value"]:
                continue
            m = re.search(r"<tools>\s*(\[.*?\])\s*</tools>", turns[0]["value"], re.S)     # the JSON list of tools
            if not m:
                continue
            spans = [(turn("system", TOOL_SYSTEM.format(tools=m.group(1))), False)]
            for t in turns[1:]:
                if t["from"] == "gpt":
                    spans += [("<|im_start|>assistant\n", False), (t["value"].strip() + "<|im_end|>", True), ("\n", False)]
                else:
                    spans.append((turn(ROLES[t["from"]], t["value"].strip()), False))
            if sum(len(s) for s, _ in spans) <= max_chars:
                examples.append(spans)
    return examples


def tools_prompt(tools, messages):
    return turn("system", TOOL_SYSTEM.format(tools=json.dumps(tools))) + chat_prompt(messages)


# The demo's tools: a schema the model reads, and a Python function our code runs.
PRICES = {"AAPL": 229.87, "NVDA": 135.40, "MSFT": 424.56, "TSLA": 338.23}
TICKERS = {"apple": "AAPL", "nvidia": "NVDA", "microsoft": "MSFT", "tesla": "TSLA"}


def get_stock_price(company):
    """A stand-in for a market-data API. The prices are made up."""
    key = TICKERS.get(company.lower().replace(" inc.", "").replace(" inc", "").strip(), company.upper())
    return {"company": company, "price": PRICES[key]} if key in PRICES else {"error": f"unknown company {company!r}"}


DEMO_TOOLS = [{"type": "function", "function": {
    "name": "get_stock_price", "description": "Get the current stock price of a company",
    "parameters": {"type": "object", "properties": {"company": {"type": "string", "description": "The name of the company"}},
                   "required": ["company"]}}}]
FUNCTIONS = {"get_stock_price": get_stock_price}


def run_with_tools(model, tok, question, tools=DEMO_TOOLS, functions=FUNCTIONS, max_rounds=3):
    """A minimal harness: generate, run any tool call the model wrote, append the result, generate again."""
    messages = [("user", question)]
    print(tools_prompt(tools, messages), end="", flush=True)
    for _ in range(max_rounds):
        reply = complete(model, tok, tools_prompt(tools, messages), temperature=0, max_new_tokens=160, show_prompt=False)
        messages.append(("assistant", reply.strip()))
        calls = re.findall(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", reply, re.S)
        if not calls:
            return messages
        results = []
        for c in calls:
            try:
                call = json.loads(c)
                results.append({"name": call["name"], "content": functions[call["name"]](**call["arguments"])})
            except Exception as e:                       # a malformed call goes back to the model as an error
                results.append({"error": f"{type(e).__name__}: {e}"})
        result = "\n".join(f"<tool_response>\n{json.dumps(r)}\n</tool_response>" for r in results)
        messages.append(("tool", result))
        print(f"<|im_end|>\n\n    [our code ran the call and appended the result]\n\n{turn('tool', result)}<|im_start|>assistant\n", end="", flush=True)
    return messages


# %% [markdown]
# ## Run it
#
# From a terminal: `python finetune_demo.py <command> <task>`, where the task is `poems`, `chat` or `tools`.
#
# * `data`: show the data and one training example
# * `before`: generate with the base model
# * `train --steps 100 --name live`: fine-tune and save an adapter
# * `after`: generate with the saved adapter (`--name live` for the one you just trained)

# %%
TASKS = {
    "poems": dict(load=load_poems, max_tokens=512, batch_size=8, adapter="poems", what="poems of at most 2,000 characters"),
    "chat": dict(load=load_dolly, max_tokens=512, batch_size=8, adapter="chat", what="instruction/answer pairs"),
    "tools": dict(load=load_tools, max_tokens=1024, batch_size=4, adapter="tools", what="tool-calling conversations"),
}
POEM_PROMPTS = [("My Name", "Edgar Allan Poe"), ("My Name", "Emily Dickinson")]
CHAT_PROMPTS = ["Explain what a heuristic is in A* search, in two sentences.", "Give me three tips for studying for a final exam."]
TOOL_PROMPTS = ["What is Nvidia's stock price right now?", "Write one sentence about why the sky is blue."]


def split(examples, n_valid=200, seed=0):
    examples = examples[:]
    random.Random(seed).shuffle(examples)
    return examples[n_valid:], examples[:n_valid]


def demo(model, tok, task, args):
    if task == "poems":
        for title, author in ([(args.title, args.author)] if args.title else POEM_PROMPTS):
            print("=" * 78)
            complete(model, tok, poem_header(title, author, args.themes), max_new_tokens=args.max_new_tokens,
                     temperature=args.temperature, seed=args.seed)
            print()
    elif task == "chat":
        for q in ([args.ask] if args.ask else CHAT_PROMPTS):
            print("=" * 78)
            complete(model, tok, chat_prompt([("user", q)]), max_new_tokens=args.max_new_tokens, temperature=0.7, seed=args.seed)
            print()
    else:
        for q in ([args.ask] if args.ask else TOOL_PROMPTS):
            print("=" * 78)
            run_with_tools(model, tok, q)
            print()


def main(argv):
    import argparse
    ap = argparse.ArgumentParser(description="Fine-tune a base language model with LoRA: poems, chat, or tool calling.")
    ap.add_argument("cmd", choices=["data", "before", "train", "after"])
    ap.add_argument("task", choices=list(TASKS))
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--eval-every", type=int, default=0)
    ap.add_argument("--checkpoints", default="", help="comma-separated steps at which to save a copy of the weights")
    ap.add_argument("--subset", type=int, default=0, help="train on only this many examples (to show overfitting)")
    ap.add_argument("--train-markers", action="store_true", help="LoRA: also train the embedding rows of the chat and tool markers")
    ap.add_argument("--full", action="store_true", help="train every weight instead of a LoRA adapter (use --lr 2e-5)")
    ap.add_argument("--name", default=None, help="adapter folder under adapters/ (default: the task's full run)")
    ap.add_argument("--title"), ap.add_argument("--author", default=""), ap.add_argument("--themes", default="")
    ap.add_argument("--ask", help="chat/tools: your own question")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max-new-tokens", type=int, default=220)
    args = ap.parse_args(argv)
    T = TASKS[args.task]
    tok = load_tokenizer()

    if args.cmd == "data":
        train_set, valid = split(T["load"]())
        print(f"{len(train_set) + len(valid)} {T['what']}: {len(train_set)} to train on, {len(valid)} held out\n")
        show_example(tok, train_set[0])
    elif args.cmd == "train":
        train_set, valid = split(T["load"]())
        if args.subset:
            train_set = train_set[:args.subset]
            print(f"training on a subset of {len(train_set)} examples", flush=True)
        if args.full:
            model = load_base(dtype=torch.float32 if DEVICE == "cuda" else None)
            print(f"full fine-tune: training all {sum(p.numel() for p in model.parameters()):,} weights", flush=True)
        else:
            model = add_lora(load_base(), marker_ids=[tok.convert_tokens_to_ids(m) for m in MARKERS] if args.train_markers else None)
        print(f"held-out loss before: {validation_loss(model, tok, valid, T['max_tokens']):.3f}", flush=True)
        train(model, tok, train_set, valid, name=args.name or "live-" + args.task, steps=args.steps, max_tokens=T["max_tokens"],
              batch_size=T["batch_size"], lr=args.lr, eval_every=args.eval_every,
              checkpoints=[int(x) for x in args.checkpoints.split(",") if x])
        print(f"held-out loss after:  {validation_loss(model, tok, valid, T['max_tokens']):.3f}", flush=True)
    else:
        model = load_base().eval() if args.cmd == "before" else load_finetuned(args.name or T["adapter"])
        demo(model, tok, args.task, args)


if __name__ == "__main__" and "ipykernel" not in sys.modules:
    main(sys.argv[1:])
