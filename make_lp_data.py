"""Token-by-token probabilities for the lecture slides: what the base model and the fine-tunes write, and how likely each token was.

    python make_lp_data.py explore base "What is the capital of France?"      # try prompts
    python make_lp_data.py build                                              # write outputs/lp_data.json

Every number is the model's raw next-token distribution (temperature 1), as in the old OpenAI Playground's "show probabilities".
"""
import json, sys
import torch
import finetune_demo as D

OUT = D.HERE / "outputs" / "lp_data.json"


@torch.no_grad()
def distributions(model, tok, ids, start, k=5):
    """For each position from `start` on: the token there, its probability, and the k most likely alternatives."""
    x = torch.tensor([ids]).to(D.DEVICE)
    logp = torch.log_softmax(model(input_ids=x).logits[0].float(), -1).cpu()
    rows = []
    for i in range(start, len(ids)):
        d = logp[i - 1]
        top = torch.topk(d, k)
        rows.append({"t": tok.decode([ids[i]]), "lp": round(d[ids[i]].item(), 4),
                     "top": [[tok.decode([j]), round(v, 4)] for v, j in zip(top.values.tolist(), top.indices.tolist())]})
    return rows


@torch.no_grad()
def sample(model, tok, prompt, max_new_tokens=60, temperature=0.8, seed=0, stop=("<|endoftext|>", "<|im_end|>")):
    """Sample a continuation, then read off the distribution at every generated position."""
    torch.manual_seed(seed)
    inputs = tok(prompt, return_tensors="pt").to(D.DEVICE)
    kw = dict(do_sample=True, temperature=temperature, top_p=0.95) if temperature > 0 else dict(do_sample=False)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id,
                         eos_token_id=[tok.convert_tokens_to_ids(s) for s in stop], **kw)[0].tolist()
    n = inputs["input_ids"].shape[1]
    return {"prompt": prompt, "tokens": distributions(model, tok, out, n), "temperature": temperature, "seed": seed}


def score(model, tok, prompt, text):
    """The probabilities the model gives to a text we supply, after a prompt."""
    a, b = tok(prompt)["input_ids"], tok(text)["input_ids"]
    return {"prompt": prompt, "tokens": distributions(model, tok, a + b, len(a))}


def show(panel):
    print(panel["prompt"] + "‖" + "".join(t["t"] for t in panel["tokens"]))
    print(f"   [{len(panel['tokens'])} tokens, total logprob {sum(t['lp'] for t in panel['tokens']):.1f}]\n")


def load(which):
    return D.load_base().eval() if which == "base" else D.load_finetuned(which)


if __name__ == "__main__":
    tok = D.load_tokenizer()
    if sys.argv[1] == "explore":
        model = load(sys.argv[2])
        for prompt in sys.argv[3:]:
            prompt = prompt.replace("\\n", "\n")
            if prompt.startswith("chat:"):
                prompt = D.chat_prompt([("user", prompt[5:])])
            for seed in range(3):
                show(sample(model, tok, prompt, seed=seed))
    elif sys.argv[1] == "build":
        # usage: build <poems adapter> <chat adapter> <output tag>
        poems_name, chat_name, tag = sys.argv[2], sys.argv[3], sys.argv[4]
        STUDY, JOKE = "Hi! Can you help me study for my AI final?", "Tell me a joke."
        POE, DICKINSON = "Edgar Allan Poe", "Emily Dickinson"
        # The two poems GPT-3 wrote in 2022 after fine-tuning (they are on the lecture slide, and in nobody's training data).
        GPT3 = {
            "dickinson": "My name is that sweet riddle – tell it to me –\nI whisper, “You!” – and that tells it to me –\nI whisper “You!” to you – and that tells it –\nI cannot tell it – but you can – to me –",
            "poe": "Ingrate, beware!\nKnow thou my name —\nStarve not my flame —\nAdorner of shame!\n\nI am the gold\nThat lies beneath\nThe midnight mine —\nThe dream beneath the tear —",
        }
        seeds = range(4)
        data = {"model": D.MODEL, "poems_adapter": poems_name, "chat_adapter": chat_name}
        head = lambda a: D.poem_header("My Name", a)

        m = load("base")
        data["base-study"] = [sample(m, tok, STUDY, 50, seed=s) for s in seeds]
        data["base-joke"] = [sample(m, tok, JOKE, 50, seed=s) for s in seeds]
        data["base-chat-study"] = [sample(m, tok, D.chat_prompt([("user", STUDY)]), 50, seed=s) for s in seeds]
        data["base-poe"] = [sample(m, tok, head(POE), 90, seed=s) for s in seeds]
        data["base-dickinson"] = [sample(m, tok, head(DICKINSON), 90, seed=s) for s in seeds]
        for k, text in GPT3.items():
            data[f"base-score-{k}-as-poe"] = score(m, tok, head(POE), text)
            data[f"base-score-{k}-as-dickinson"] = score(m, tok, head(DICKINSON), text)
        del m

        m = load(chat_name)
        data["chat-study"] = [sample(m, tok, D.chat_prompt([("user", STUDY)]), 80, temperature=0.7, seed=s) for s in seeds]
        data["chat-joke"] = [sample(m, tok, D.chat_prompt([("user", JOKE)]), 80, temperature=0.7, seed=s) for s in seeds]
        data["chat-raw-study"] = [sample(m, tok, STUDY, 50, seed=s) for s in seeds]
        del m

        m = load(poems_name)
        data["poet-poe"] = [sample(m, tok, head(POE), 110, seed=s) for s in seeds]
        data["poet-dickinson"] = [sample(m, tok, head(DICKINSON), 110, seed=s) for s in seeds]
        for k, text in GPT3.items():
            data[f"poet-score-{k}-as-poe"] = score(m, tok, head(POE), text)
            data[f"poet-score-{k}-as-dickinson"] = score(m, tok, head(DICKINSON), text)

        out = OUT.with_name(f"lp_data-{tag}.json")
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(data, ensure_ascii=False))
        for k, v in data.items():
            if isinstance(v, list):
                print("#####", k); [show(p) for p in v]
            elif isinstance(v, dict):
                print("#####", k, round(sum(t["lp"] for t in v["tokens"]), 2))
        print("wrote", out)
    elif sys.argv[1] == "ckpt":
        # usage: ckpt <chat|poems> <adapter with checkpoints> <output tag>: the same prompt, sampled at each saved checkpoint
        task, name, tag = sys.argv[2], sys.argv[3], sys.argv[4]
        if task == "chat":
            prompt, n, temp = D.chat_prompt([("user", "Hi! Can you help me study for my AI final?")]), 60, 0.7
        else:
            prompt, n, temp = D.poem_header("My Name", "Emily Dickinson"), 110, 0.8
        steps = sorted(int(p.name.split("-")[1]) for p in (D.ADAPTERS / name).glob("checkpoint-*"))
        data = {"model": D.MODEL, "adapter": name, "log": D.load_log(name), "samples": {}}
        for step in [0] + steps + ["final"]:
            m = load("base") if step == 0 else load(name if step == "final" else f"{name}/checkpoint-{step}")
            data["samples"][str(step)] = [sample(m, tok, prompt, n, temperature=temp, seed=s) for s in range(3)]
            print("##### step", step); [show(p) for p in data["samples"][str(step)]]
            del m
        out = OUT.with_name(f"lp_ckpt-{task}-{tag}.json")
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(data, ensure_ascii=False))
        print("wrote", out)
    elif sys.argv[1] == "extra":
        # usage: extra <poems adapter> <output tag>: more poets from the poetry fine-tune
        name, tag = sys.argv[2], sys.argv[3]
        m, data = load(name), {"model": D.MODEL, "adapter": name}
        for key, author in (("komunyakaa", "Yusef Komunyakaa"), ("shakespeare", "William Shakespeare"), ("whitman", "Walt Whitman")):
            data[f"poet-{key}"] = [sample(m, tok, D.poem_header("My Name", author), 110, seed=s) for s in range(4)]
            print("#####", key); [show(p) for p in data[f"poet-{key}"]]
        out = OUT.with_name(f"lp_extra-{tag}.json")
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(data, ensure_ascii=False))
        print("wrote", out)
