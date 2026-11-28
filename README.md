# Watch It Think

![Dragging the layer slider until "Paris" appears, running the induction test, and steering a sentence toward the ocean](assets/demo.gif)

Watch It Think opens up a language model while it writes. Type a prompt and see what the model
would answer at every layer, which earlier tokens each attention head reads, which heads copy
patterns they have seen before, and how pushing one direction through its activations changes
what it writes. The main model is Qwen3-1.7B-Base, with Qwen3-0.6B and OpenAI's GPT-2 small
next to it for comparison. The models, hooks and methods are all written from scratch in
PyTorch: no TransformerLens, nnsight or `transformers` at runtime.

**Live app:** [louisbensard--watch-it-think-web.us-east.modal.run](https://louisbensard--watch-it-think-web.us-east.modal.run)
(the first visit after an idle spell takes about 35 s while the models load)

## What you can see

- **Layers:** the logit lens. Pick any token and drag through the layers to watch the
  model's guess for the next token form. For "The capital of France is", Qwen3-1.7B's top guess
  at layer 20 is a blank (" ____", 82%). " Paris" takes over at layer 21, reaches 100% at
  layers 23–25, and ends at about 50% in the final output.
- **Attention:** every head of every layer as a grid, and where the selected head looks. The
  induction test feeds a random sequence twice and outlines the heads that copy it forward.
- **Steering:** build a direction from two concepts ("the ocean" minus "outer space"), add it
  to the model's activations, and compare the steered text with the baseline.
- **Compare models:** the same measurements for every model side by side.

## How it works

Every method reads or edits the residual stream with forward hooks
([interp/hooks.py](interp/hooks.py)). Layers are 1-indexed (layer *L* is the residual after
block *L*); heads are 0-indexed and named `layer.head`.

**Logit lens** ([interp/logit_lens.py](interp/logit_lens.py)). The residual after each block is
passed through the model's own final norm and unembedding, as if the network stopped there:
`p_L = softmax(W_U · norm_f(h_L))`. At the last layer this is exactly the model's output
distribution, which the tests check. The chart under the slider follows the probability of
the final answer across layers, so you can see the layer where it first wins.

**Attention** ([interp/attention.py](interp/attention.py)). Each attention module computes its
softmax explicitly and passes the pattern through an identity module that a hook can read:
`A = softmax(q·kᵀ / √d_head + causal mask)`, after RoPE (and Qwen3's per-head q/k norm). The
right panel shows one row of `A`: how much the selected position reads from each earlier token.

**Induction heads** ([interp/induction.py](interp/induction.py)). The test sequence is
`[bos] + R + R`, where `R` is 40 token ids drawn uniformly from [1000, 20000). An induction
head, at position *i* in the second copy, attends to the token right after the first
occurrence of the current token: position *i − 40 + 1*. A head's score is that attention
weight averaged over the 40 positions of the second copy and 8 random seeds. Heads scoring
≥ 0.4 count as induction heads.

**Steering** ([interp/steering.py](interp/steering.py)). For each concept, 24 sentences (or 12
templates filled in with your own words) are run through the model, and the residuals after
layer *L* are averaged over every token: `d = mean(h_L | toward) − mean(h_L | away)`. During
generation, `(strength / 8) × 2 × d` is added after block *L* at every position, for strength
−8 to +8. Both the baseline and the steered text are decoded greedily from the same prompt,
so the only difference between them is the push.

## Results

Measured live by the app on each model's own weights (`/api/compare`):

| | Qwen3 1.7B | Qwen3 0.6B | GPT-2 small (2019) |
|---|---|---|---|
| Parameters | 1,721M | 596M | 124M |
| Layers × heads | 28 × 16 | 28 × 16 | 12 × 12 |
| Facts known (top-1 at the last layer, 20 prompts) | 18 / 20 | 20 / 20 | 11 / 20 |
| Layer where a known answer first becomes top-1 (mean) | 19.3 of 28 | 21.9 of 28 | 7.7 of 12 |
| Induction heads (score ≥ 0.4) | 12 | 12 | 13 |
| Strongest induction head | 16.14 (0.99) | 16.14 (0.99) | 5.5 (0.94) |

The fact prompts are in [data/factual_prompts.json](data/factual_prompts.json). With only 20
prompts, the 18 vs 20 gap between the two Qwen3 models is two prompts, not a ranking.

One surprise: the two Qwen3 models have the *same* induction heads, at the same layer and head
indices, with scores that correlate at 0.99 across all 448 heads, even though their hidden
sizes differ (2048 vs 1024). Our guess is that the smaller model was derived from the larger
one, but we haven't confirmed it.

## The models

- [model/qwen3.py](model/qwen3.py): Qwen3 from scratch (RMSNorm, grouped-query attention, q/k
  norm, RoPE, SwiGLU, tied embeddings, a KV cache). It matches `transformers` to 1e-10 on a
  tiny random model, and the real 0.6B is checked end to end in the tests. Served in bfloat16.
- [model/gpt.py](model/gpt.py): GPT-2 with learned or rotary positions. OpenAI's weights are
  converted by [model/convert_openai.py](model/convert_openai.py) and match `transformers` on 3
  prompts to 1e-4.
- [models.yaml](models.yaml) lists what the app loads; any model whose weights don't resolve
  is skipped.

## Training our own GPT-2 (pending)

The plan is two GPT-2 124M models trained from scratch on the same data with the same
hyperparameters, one with learned position embeddings and one with RoPE, plus a 3-seed
ablation at a smaller scale. The models are already in [models.yaml](models.yaml) and the
Compare tab, shown as "not trained yet". Training data, setup, cost, plots and the
"RoPE vs learned positions" results will be added here once the runs are done.

## Run it yourself

Needs Python 3.11, Node 20 and about 8 GB of free memory for the three models.

```bash
make setup     # .venv with the Python packages, plus the frontend's npm packages
make serve     # builds the frontend and serves everything at http://localhost:8000
```

The first start downloads the weights (about 5 GB) and precomputes the induction and fact
scores; later starts take about 10 s. On an M3 Pro, a short prompt's lens takes about 0.3 s,
and a long sequence's first view about 2 s; after that, each token and head click reuses the
cached forward pass.

| Command | What it does |
|---|---|
| `make dev` | API with auto-reload on :8000, Next.js dev server on :3000 |
| `make test` | The test suite, on CPU (about a minute) |
| `make deploy` | Fills the Modal weights volume, deploys the app to Modal (CPU) and prints its URL |
| `.venv/bin/python scripts/record_demo.py` | Re-records `assets/demo.gif` against a running `make serve` |

## Layout

```
model/     gpt.py, qwen3.py, loaders, tokenizers, registry
interp/    hooks, logit lens, attention, induction, steering, fact recall
api/       FastAPI app (main.py), Modal deployment (modal_app.py)
web/       Next.js frontend (static export)
data/      steering concepts, factual prompts
tests/     pytest suite
```

## License

MIT
