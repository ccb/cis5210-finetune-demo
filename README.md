# Fine-tuning demo for CIS 5210

Three fine-tunes of one open-weight base model, [Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B), for a lecture on post-training
(CIS 5210, Artificial Intelligence, University of Pennsylvania).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ccb/cis5210-finetune-demo/blob/main/finetune_demo_colab.ipynb)

| | Data | What the model learns |
|---|---|---|
| Poems | about 13,000 poems from the Poetry Foundation (not included here) | title + author → a poem |
| Chat | [Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) | to answer a `user` turn and stop |
| Tools | [Hermes function calling v1](https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1) | to write a `<tool_call>` when a tool would help |

The notebook is a "cooking show". Training cells are commented out, the saved training logs, loss curves and checkpoint samples are shown,
and the finished LoRA adapters in `adapters/` are loaded for the live part. To train for yourself, uncomment a training cell.

## Files

- `finetune_demo_colab.ipynb`: the notebook. Its first cell downloads the two public datasets.
- `finetune_demo.py`: the same code as a script (`python finetune_demo.py train chat --steps 100`). `make_notebook.py` builds the notebook from it.
- `modal_train.py`: runs the fine-tunes on a rented GPU with [Modal](https://modal.com).
- `make_lp_data.py`: samples text with per-token probabilities, for the lecture slides.
- `adapters/`: three LoRA adapters (about 70 MB each), each with its `training_log.json`.
- `logs/chat-overfit-full.json`: a run that overfits on purpose (400 examples, 16 passes).
- `outputs/lp_ckpt-poems-7b.json`: samples from checkpoints of the poetry run on Qwen2.5-7B.

The adapters are teaching examples and are not meant for any other use.
