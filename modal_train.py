"""Run the fine-tunes from finetune_demo.py on a cloud GPU with Modal (https://modal.com).

    modal run --detach modal_train.py                     # every job in JOBS, in parallel
    modal run --detach modal_train.py --only poems-7b     # one job
    modal volume get cis5210-finetune adapters/poems-7b adapters/     # copy a result back to this folder
"""
import modal

app = modal.App("cis5210-finetune-demo")
volume = modal.Volume.from_name("cis5210-finetune", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", "transformers", "peft", "accelerate")
    .env({"HF_HOME": "/vol/hf", "DEMO_ADAPTERS": "/vol/adapters"})
    .add_local_file("finetune_demo.py", "/root/demo/finetune_demo.py")
    .add_local_file("make_lp_data.py", "/root/demo/make_lp_data.py")
    .add_local_dir("data", "/root/demo/data", ignore=["**/func-calling-singleturn.json"])
)

BIG, SMALL = "Qwen/Qwen2.5-7B", "Qwen/Qwen2.5-1.5B"
# name: (task, model, steps, extra arguments). One pass over the data is 1620 steps for poems, 1790 for chat, 1080 for tools.
JOBS = {
    "poems-7b": ("poems", BIG, 1600, []),
    "chat-7b": ("chat", BIG, 1700, []),
    "tools-7b": ("tools", BIG, 1000, []),
    "poems": ("poems", SMALL, 1600, []),
    "chat": ("chat", SMALL, 1700, []),
    "tools": ("tools", SMALL, 1000, []),
    # the same chat runs again, saving checkpoints along the way, and one run that overfits on purpose
    "chat-7b-ckpt": ("chat", BIG, 1700, ["--eval-every", "50", "--checkpoints", "10,25,50,100,200,400,800"]),
    "chat-ckpt": ("chat", SMALL, 1700, ["--eval-every", "50", "--checkpoints", "10,25,50,100,200,400,800"]),
    "chat-overfit": ("chat", SMALL, 800, ["--eval-every", "25", "--subset", "400"]),
    "poems-7b-ckpt": ("poems", BIG, 1600, ["--eval-every", "50", "--checkpoints", "25,100,400"]),
    # 2026-12-01: LoRA alone cannot learn which marker to write (their rows are untrained and identical in the base model).
    # Either train every weight, or train the marker rows along with the adapter.
    "chat-full-ckpt": ("chat", SMALL, 1700, ["--full", "--lr", "2e-5", "--eval-every", "50", "--checkpoints", "10,25,50,100,200,400,800"]),
    "chat-overfit-full": ("chat", SMALL, 800, ["--full", "--lr", "2e-5", "--eval-every", "25", "--subset", "400"]),
    "tools-1.5b-full": ("tools", SMALL, 1000, ["--full", "--lr", "2e-5"]),
    "chat-markers": ("chat", SMALL, 1700, ["--train-markers"]),
    "tools-markers": ("tools", SMALL, 1000, ["--train-markers"]),
    "poems-1.5b-full": ("poems", SMALL, 1600, ["--full", "--lr", "2e-5"]),
    "chat-1.5b-full": ("chat", SMALL, 1700, ["--full", "--lr", "2e-5"]),
}


def _finetune(name: str):
    import os, subprocess
    task, model, steps, extra = JOBS[name]
    env = dict(os.environ, DEMO_MODEL=model, PYTHONUNBUFFERED="1")
    run = lambda *a, **k: subprocess.run(["python", "/root/demo/finetune_demo.py", *a], check=True, env=env, **k)
    run("train", task, "--steps", str(steps), "--name", name, *(extra if "--eval-every" in extra else ["--eval-every", "100", *extra]))
    volume.commit()
    os.makedirs("/vol/outputs", exist_ok=True)
    with open(f"/vol/outputs/after-{name}.txt", "w") as f:
        run("after", task, "--name", name, "--seed", "1", stdout=f)
    print(open(f"/vol/outputs/after-{name}.txt").read())
    volume.commit()
    return name



@app.function(image=image, gpu=["L40S", "A100-40GB", "A100-80GB", "H100"], volumes={"/vol": volume}, timeout=4 * 3600)
def finetune_small(name: str):          # 48 GB GPU: the 1.5B model, LoRA or full
    return _finetune(name)


@app.function(image=image, gpu="A100-80GB", volumes={"/vol": volume}, timeout=4 * 3600)
def finetune_big(name: str):            # 80 GB GPU: LoRA on the 7B model (batches of 8 ran out of memory on 48 GB)
    return _finetune(name)


@app.function(image=image, gpu=["L40S", "A100-80GB", "H100"], volumes={"/vol": volume}, timeout=3600)
def lp_data(model: str, poems: str, chat: str, tag: str):
    """Token probabilities for the lecture slides (see make_lp_data.py)."""
    import os, shutil, subprocess
    volume.reload()
    subprocess.run(["python", "/root/demo/make_lp_data.py", "build", poems, chat, tag], check=True, cwd="/root/demo",
                   env=dict(os.environ, DEMO_MODEL=model, PYTHONUNBUFFERED="1"))
    os.makedirs("/vol/outputs", exist_ok=True)
    shutil.copy(f"/root/demo/outputs/lp_data-{tag}.json", "/vol/outputs/")
    volume.commit()


@app.function(image=image, gpu=["L40S", "A100-80GB", "H100"], volumes={"/vol": volume}, timeout=3600)
def lp_job(model: str, args: list[str], outfile: str):
    """Any make_lp_data.py command; copies its output file to the volume."""
    import os, shutil, subprocess
    volume.reload()
    subprocess.run(["python", "/root/demo/make_lp_data.py", *args], check=True, cwd="/root/demo",
                   env=dict(os.environ, DEMO_MODEL=model, PYTHONUNBUFFERED="1"))
    os.makedirs("/vol/outputs", exist_ok=True)
    shutil.copy(f"/root/demo/outputs/{outfile}", "/vol/outputs/")
    volume.commit()
    return outfile


@app.local_entrypoint()
def more(which: str = "chat,build,poems,extra"):
    """Checkpoint samples, slide data for the 1.5B model, and extra poets."""
    todo = {"chat": (SMALL, ["ckpt", "chat", "chat-full-ckpt", "1.5b"], "lp_ckpt-chat-1.5b.json"),
            "build": (SMALL, ["build", "poems", "chat-full-ckpt", "1.5b"], "lp_data-1.5b.json"),
            "poems": (BIG, ["ckpt", "poems", "poems-7b-ckpt", "7b"], "lp_ckpt-poems-7b.json"),
            "extra": (BIG, ["extra", "poems-7b", "7b"], "lp_extra-7b.json")}
    calls = [(k, lp_job.spawn(*todo[k])) for k in which.split(",")]
    for k, c in calls:
        try:
            print("finished", c.get())
        except Exception as e:
            print("FAILED", k, type(e).__name__, str(e)[:300])


@app.local_entrypoint()
def slides(tag: str = "7b"):
    if tag == "7b":
        lp_data.remote(BIG, "poems-7b", "chat-7b", "7b")
    else:
        lp_data.remote(SMALL, "poems", "chat-full-ckpt", "1.5b")


@app.local_entrypoint()
def main(only: str = ""):
    names = [n for n in only.split(",") if n] or list(JOBS)
    calls = [(finetune_big if JOBS[n][1] == BIG else finetune_small).spawn(n) for n in names]
    for n, c in zip(names, calls):
        try:
            print("finished", c.get())
        except Exception as e:
            print("FAILED", n, type(e).__name__, str(e)[:300])
