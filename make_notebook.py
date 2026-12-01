"""Build finetune_demo.ipynb from finetune_demo.py (cells split on '# %%' lines), then add the cells that run the demo.

The notebook is a "cooking show": the long-running steps (training) are commented out, their saved output is shown
(training logs, loss curves, samples from checkpoints), and the finished models are loaded for the live part.
"""
import re, sys
from pathlib import Path
import nbformat as nbf

HERE = Path(__file__).resolve().parent
COLAB = "--colab" in sys.argv          # the version for students: it downloads the data and the finished adapters
REPO = "https://github.com/ccb/cis5210-finetune-demo"
SETUP = ("# Needs: pip install torch transformers peft matplotlib   (and the data/, adapters/, logs/ and outputs/ folders next to this notebook)"
         if not COLAB else f'''# Run this cell first. On Colab: Runtime > Change runtime type > T4 GPU.
!pip install -q transformers peft huggingface_hub
import os, shutil
if not os.path.exists("adapters"):                  # the finished adapters, training logs and checkpoint samples
    !git clone -q --depth 1 {REPO}.git
    %cd cis5210-finetune-demo
from huggingface_hub import hf_hub_download
os.makedirs("data/dolly", exist_ok=True)
os.makedirs("data/hermes", exist_ok=True)
shutil.copy(hf_hub_download("databricks/databricks-dolly-15k", "databricks-dolly-15k.jsonl", repo_type="dataset"), "data/dolly/")
for f in ("glaive-function-calling-5k.json", "func-calling.json"):
    shutil.copy(hf_hub_download("NousResearch/hermes-function-calling-v1", f, repo_type="dataset"), "data/hermes/")''')
src = (HERE / "finetune_demo.py").read_text().replace("# SETUP_CELL", SETUP)
src = src.split("# %% [markdown]\n# ## Run it")[0]          # the command-line part is replaced by the cells below
nb = nbf.v4.new_notebook()
for chunk in re.split(r"^# %%", src, flags=re.M)[1:]:
    kind, _, body = chunk.partition("\n")
    body = body.strip("\n")
    if not body:
        continue
    if "[markdown]" in kind:
        nb.cells.append(nbf.v4.new_markdown_cell("\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.splitlines())))
    else:
        nb.cells.append(nbf.v4.new_code_cell(body))

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
nb.cells += [
    md("# The demo\n\nThis part is a cooking show. Training takes from ten minutes to an hour, so the training cells are **commented out** "
       "and the cell after each one shows what that run printed and saved. The finished models are then loaded and used live.\n\n"
       "Everything above this point only defines functions. Run it once (Run All Above), then step through the cells below."),
    code("def split(examples, n_valid=200, seed=0):\n    examples = examples[:]\n    random.Random(seed).shuffle(examples)\n    return examples[n_valid:], examples[:n_valid]\n\n\n"
         "def show_log(name, every=100):\n    \"\"\"Print what a finished training run logged.\"\"\"\n    for r in load_log(name):\n"
         "        if 'valid_loss' in r and r['step'] % every == 0:\n"
         "            print(f\"step {r['step']:5d}   \" + (f\"train loss {r['train_loss']:.3f}   \" if 'train_loss' in r else ' ' * 19)\n"
         "                  + f\"held-out loss {r['valid_loss']:.3f}   {r['minutes']:.1f} min\")\n\n\n"
         "def saved(name):\n    return json.loads((HERE / name).read_text())\n\n\n"
         "def text_of(sample):\n    return sample['prompt'] + ''.join(t['t'] for t in sample['tokens'])\n\n\n"
         "tok = load_tokenizer()\nbase = load_base().eval()"),

    md("## 1. Poems\n\n### The data\n\n`[[double brackets]]` mark context. The loss is counted on everything else."),
    code("if (DATA / 'poetry_foundation.csv').exists():\n    poems, poems_valid = split(load_poems())\n    print(len(poems), 'poems to train on,', len(poems_valid), 'held out\\n')\n"
         "else:\n    poems = poems_valid = None\n    print('The file of poems is not distributed with this notebook. The poetry model below was trained on it ahead of time.\\n')\n\n"
         "# One training example (a poem by Emily Dickinson, who died in 1886)\n"
         "show_example(tok, [(poem_header('The Poets light but Lamps — (930)', 'Emily Dickinson', 'living, death, nature, stars, planets, heavens'), False),\n"
         "                   ('The Poets light but Lamps —\\nThemselves — go out —\\nThe Wicks they stimulate\\nIf vital Light\\n\\n"
         "Inhere as do the Suns —\\nEach Age a Lens\\nDisseminating their\\nCircumference —<|endoftext|>', True)])"),
    md("### Before fine-tuning (live)\n\nThe base model has read plenty of poetry. Watch where it stops, or doesn't."),
    code("_ = complete(base, tok, poem_header('My Name', 'Emily Dickinson'), seed=2)"),
    md("### Fine-tuning (done ahead of time)\n\nOne pass over the poems: 1,600 steps of 8 poems, about 10 minutes on a rented GPU or about 75 minutes on a laptop."),
    code("# model = add_lora(load_base())\n# log = train(model, tok, poems, poems_valid, name='poems', steps=1600, max_tokens=512, eval_every=100)\n\nshow_log('poems')"),
    md("### Reading the loss curve\n\n* **Training loss** (grey) is measured on the batch the model just trained on. It is noisy because every batch is different.\n"
       "* **Held-out loss** (purple) is measured on 200 poems the model never trains on. This is the one to watch.\n\n"
       "Here the held-out loss falls only slightly. The base model was already a good model of poetry. "
       "What changed is the behaviour you are about to see: the format, the voice, and stopping."),
    code("plot_loss(('Poems: Qwen2.5-1.5B + LoRA', load_log('poems')))"),
    md("### Checkpoints\n\nA **checkpoint** is a copy of the weights saved partway through training. You keep them to restart a crashed job, "
       "to go back to the step with the lowest held-out loss, and to see how the model changes as it trains.\n\n"
       "These samples are from the same run on a larger model (Qwen2.5-7B), with checkpoints saved at steps 25, 100 and 400. Same prompt and same random seed each time."),
    code("# train(model, tok, poems, poems_valid, name='poems-7b-ckpt', steps=1600, max_tokens=512, eval_every=50, checkpoints=[25, 100, 400])\n\n"
         "ck = saved('outputs/lp_ckpt-poems-7b.json')\nfor step in ['0', '25', '400', 'final']:\n"
         "    print('=' * 30, 'before training' if step == '0' else f'checkpoint: step {step}', '=' * 30)\n    print(text_of(ck['samples'][step][2])[:520], '\\n')"),
    md("### After fine-tuning (live)\n\nLoad the finished adapter (a 70 MB file) on top of the base model."),
    code("poet = load_finetuned('poems')"),
    code("_ = complete(poet, tok, poem_header('My Name', 'Emily Dickinson'))"),
    code("_ = complete(poet, tok, poem_header('My Name', 'Edgar Allan Poe'))"),
    code("# Your turn: any title, any author, optional themes.\n_ = complete(poet, tok, poem_header('Ode to the Final Exam', 'Walt Whitman', themes='school and learning'))"),

    md("## 2. Chat\n\n### The data\n\n15,000 instructions with answers written by people (Dolly 15k), in chat format."),
    code("dolly, dolly_valid = split(load_dolly())\nprint(len(dolly), 'instruction/answer pairs to train on\\n')\nshow_example(tok, dolly[1])"),
    md("### Before fine-tuning (live)\n\nFirst the bare instruction, with no chat markers. The base model treats it as the start of a document."),
    code("q = 'Hi! Can you help me study for my AI final?'\n_ = complete(base, tok, q, seed=0, max_new_tokens=60)"),
    md("Now with the chat markers. The base model has these tokens in its vocabulary but was never trained on them."),
    code("_ = complete(base, tok, chat_prompt([('user', q)]), seed=1, max_new_tokens=120)"),
    md("### A problem worth seeing: the markers are untrained\n\nIn the base model, the embedding rows for `<|im_start|>`, `<|im_end|>` and `<tool_call>` are the **same vector**. "
       "The model cannot tell them apart. A LoRA adapter that leaves those rows frozen learns *when* to end its turn, but it cannot say *which* marker to write, "
       "and what comes out is an arbitrary unused token."),
    code("E = base.get_input_embeddings().weight.float()\nids = {m: tok.convert_tokens_to_ids(m) for m in MARKERS + ['<|endoftext|>']}\n"
         "for a in MARKERS:\n    print(f'{a:14s}', '  '.join(f\"{torch.cosine_similarity(E[ids[a]], E[ids[b]], dim=0).item():+.2f} vs {b}\" for b in ids if b != a))"),
    md("The fix is to train those few rows along with the adapter (`marker_ids=...` in `add_lora`), or to fine-tune every weight. Both work."),
    md("### Fine-tuning (done ahead of time)"),
    code("# model = add_lora(load_base(), marker_ids=[tok.convert_tokens_to_ids(m) for m in MARKERS])\n"
         "# log = train(model, tok, dolly, dolly_valid, name='chat-markers', steps=1700, max_tokens=512, eval_every=100)\n\nshow_log('chat-markers')"),
    md("### Loss curves: a healthy run and an overfit run\n\nLeft: one pass over all the data. The held-out loss drops fast, then flattens. "
       "Right: only 400 examples, repeated 16 times, with every weight trained. The training loss heads to zero because the model is memorizing those 400 answers, "
       "and the held-out loss turns around and climbs. That gap is **overfitting**, and the checkpoint you want is the one at the bottom of the purple curve."),
    code("plot_loss(('All 14,300 examples, one pass', load_log('chat-markers')), ('Only 400 examples, 16 passes', saved('logs/chat-overfit-full.json')))"),
    md("### After fine-tuning (live)"),
    code("chat = load_finetuned('chat-markers')\n_ = complete(chat, tok, chat_prompt([('user', q)]), temperature=0.7)"),
    code("_ = complete(chat, tok, chat_prompt([('user', 'Give me three tips for studying for a final exam.')]), temperature=0.7)"),
    md("The poet never saw a chat, and the chat model never saw the poem header. Each adapter learned one format."),
    code("_ = complete(poet, tok, chat_prompt([('user', q)]), max_new_tokens=120)"),

    md("## 3. Tools\n\n### The data\n\nConversations in which the assistant's turn is sometimes a `<tool_call>`. Tool results come back as `tool` turns, which are context."),
    code("tools_data, tools_valid = split(load_tools())\nprint(len(tools_data), 'tool-calling conversations to train on\\n')\nshow_example(tok, tools_data[0])"),
    md("### Before fine-tuning (live)\n\nThe tool is described in the system turn. The base model does not know what to do with it."),
    code("_ = run_with_tools(base, tok, \"What is Nvidia's stock price right now?\", max_rounds=1)"),
    md("### Fine-tuning (done ahead of time)"),
    code("# model = add_lora(load_base(), marker_ids=[tok.convert_tokens_to_ids(m) for m in MARKERS])\n"
         "# log = train(model, tok, tools_data, tools_valid, name='tools-markers', steps=1000, max_tokens=1024, batch_size=4, eval_every=100)\n\n"
         "show_log('tools-markers')\nplot_loss(('Tool calling', load_log('tools-markers')))"),
    md("### After fine-tuning (live)\n\nThe model writes the call. `run_with_tools` (our code, defined above) runs `get_stock_price` and appends the result. The model then answers."),
    code("caller = load_finetuned('tools-markers')\n_ = run_with_tools(caller, tok, \"What is Nvidia's stock price right now?\")"),
    md("A question that needs no tool:"),
    code("_ = run_with_tools(caller, tok, 'Write one sentence about why the sky is blue.')"),
    md("A company the function does not know. The error goes back to the model as the tool's result."),
    code("_ = run_with_tools(caller, tok, \"What's the stock price of Penn Hospital?\")"),

    md("## Full fine-tuning and LoRA\n\n| | Full fine-tuning | LoRA |\n|---|---|---|\n| Weights trained | all 1.54 billion | 18 million (1.2%) |\n"
       "| Learning rate here | 2e-5 | 2e-4 |\n| What you save | a new model, 3 GB | an adapter, 70 MB |\n| Chat, held-out loss | 2.12 → 1.74 | 2.12 → 1.67 with the marker rows trained |\n\n"
       "To train every weight, skip `add_lora` and pass the model straight to `train` with `lr=2e-5` "
       "(from a terminal: `python finetune_demo.py train chat --full --lr 2e-5`). `modal_train.py` runs any of these on a rented GPU."),
    md("## Optional: watch a few steps of training live\n\nAbout 3 seconds per step on a laptop. Twenty steps is enough to see the loop run."),
    code("# live = add_lora(load_base(), marker_ids=[tok.convert_tokens_to_ids(m) for m in MARKERS])\n# log = train(live, tok, dolly, dolly_valid, name='live-chat', steps=20, max_tokens=512, log_every=5)"),
]
nb.metadata["kernelspec"] = {"display_name": "Python 3 (fine-tune demo)", "language": "python", "name": "finetune-demo"}
out = HERE / ("finetune_demo_colab.ipynb" if COLAB else "finetune_demo.ipynb")
if COLAB:
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["accelerator"] = "GPU"
    nb.metadata["colab"] = {"provenance": [], "gpuType": "T4"}
nbf.write(nb, out)
print("wrote", out.name, "with", len(nb.cells), "cells")
