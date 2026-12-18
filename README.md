# AutoMA demo: foundation-model supervision for modular-attention imitation learning

[![tests](https://github.com/AlexWUrobot/automa-demo/actions/workflows/tests.yml/badge.svg)](https://github.com/AlexWUrobot/automa-demo/actions/workflows/tests.yml)

A small, runnable re-implementation of the idea in

> Y. Zhou, X. Liu, Q. Vuong, H. Ben Amor,
> **"AutoMA: Automated Modular Attention enables Context-Rich Imitation Learning using Foundation Models"**.
> Project page: [auto-ma.github.io](https://auto-ma.github.io)

This is an unofficial demo for learning purposes. It is not the authors' code. When this
repo was written (Dec 2026), the project page and PDF returned 404. The method here is built
from the paper's abstract and from its predecessor, ModAttn
([Zhou et al., CoRL 2022, arXiv:2212.04573](https://arxiv.org/abs/2212.04573),
[code](https://github.com/ir-lab/ModAttn)). Details AutoMA may do differently are listed in
[What is confirmed and what is my guess](#what-is-confirmed-and-what-is-my-guess).

![AutoMA rollout: where each module looks](docs/rollout.gif)

*One AutoMA rollout on "put the yellow ball in the bowl" (`scripts/visualize.py`). The
OBJECT, DEST and GRIPPER modules each attend to the patches the VLM labelled for them.
Patches with under 5% of a module's attention are not drawn.*

## The idea in one paragraph

Imitation-learning policies that map pixels and language straight to actions need a lot of
data, and they tend to latch onto shortcuts. ModAttn (2022) split the policy into modules,
such as "find the target object" and "find the gripper". It then supervised each module's
attention, so the network had to compute those intermediate steps. That needed a human to
design the modules and label every frame. AutoMA removes the human: **an LLM writes the
module hierarchy, and a VLM produces each module's supervision labels.** The result is
distilled into one compact policy, so no large model runs at inference time.

## Pipeline and where it lives in this repo

| Step | What happens | Code |
|---|---|---|
| 1. LLM designs modules | From the task list, the LLM writes a JSON program of modules. Each module has its inputs, what it should attend to (`image:<query>`, `language:{object}`, `module:<NAME>`, `proprio`) and what it outputs (`xy:<query>`, `offset:a->b`, `action`). The design is validated as a DAG before use. | [`automa/design.py`](automa/design.py) |
| 2. VLM labels demos | For every demo frame, the VLM grounds each module's query, e.g. "red cube", "bowl", "robot gripper", as a bounding box. Boxes become patch-level attention targets and xy/offset targets. Missing boxes switch that term off for the frame. | [`automa/vlm.py`](automa/vlm.py), [`automa/data.py`](automa/data.py) |
| 3. Modular-attention policy | One query ("slot") token per module, run in design order. Each attends over `[64 image patches \| words \| proprio \| earlier modules]`, and later modules are masked out. CONTROL outputs a 4-step action chunk. | [`automa/model.py`](automa/model.py) |
| 4. Train | Behaviour cloning, plus supervised attention, plus per-module output losses. | [`automa/train.py`](automa/train.py) |
| 5. Deploy | Only the small policy runs; no LLM or VLM calls. | `rollout()` in [`automa/train.py`](automa/train.py) |

The design the offline backend produces (Claude is asked to write it in this same format):

```
LANG         inputs[-]                            attend['language:{object}']                -> None
OBJECT       inputs[LANG]                         attend['image:{object}']                   -> xy:{object}
DEST         inputs[-]                            attend['image:{destination}']              -> xy:{destination}
GRIPPER      inputs[-]                            attend['image:robot gripper']              -> xy:robot gripper
OBJ_OFFSET   inputs[OBJECT, GRIPPER]              attend['module:OBJECT', 'module:GRIPPER']  -> offset:robot gripper->{object}
DEST_OFFSET  inputs[DEST, GRIPPER]                attend['module:DEST', 'module:GRIPPER']    -> offset:robot gripper->{destination}
CONTROL      inputs[LANG, OBJ_OFFSET, DEST_OFFSET] attend[LANG, OBJ_OFFSET, DEST_OFFSET, proprio] -> action
```

## The environment

[`automa/env.py`](automa/env.py) is a 2-D tabletop rendered at 48×48 px. The table is the unit square, read as 1 m × 1 m below. Each scene has
three coloured objects (cube or ball, 5 colours), a bowl and a gripper. There are four task
families, and every scene has distractors:

| Task | Example instruction | Success |
|---|---|---|
| reach | "touch the red cube" | gripper within 4.5 cm |
| pick | "pick up the red cube" | the instructed object is grasped |
| place | "put the red cube in the bowl" | released inside the bowl |
| push | "push the red cube to the bowl" | pushed into the bowl with the gripper open |

A scripted expert solves all four (100% in the tests). Training uses 50 demos per task.

## Results

`python scripts/run_experiment.py` uses 50 demos per task (4,801 frames) and 40 epochs.
Each variant is evaluated on 50 unseen scenes per task. All three use **the same network**;
only the loss changes.

| Variant | Supervision | reach | pick | place | push | **mean** |
|---|---|---|---|---|---|---|
| **AutoMA** | actions + VLM attention + VLM module outputs | 68% | 42% | 88% | 66% | **66%** |
| outputs only (ablation) | actions + VLM module outputs | 12% | 2% | 4% | 2% | 5% |
| end-to-end baseline | actions only (ModAttn trained without rich context) | 0% | 0% | 0% | 0% | 0% |

Probes on held-out frames (`results/results.json`) show why. In AutoMA, each module puts
87–100% of its attention on its labelled keys, and OBJECT localises the instructed object
to within 3.1 cm. Without attention supervision, OBJECT's position error is 13.7 cm: it often
picks the wrong one of the three objects, because nothing forces the colour word to be
grounded.

![attention of the image modules, AutoMA vs. outputs-only](docs/attention.png)

**Read these numbers with care.** They come from one training seed, a toy environment and
a small data budget, and the VLM is simulated. The gap is large partly because 50 demos per
task is far too few for the end-to-end baseline to learn colour grounding by itself. With
more data the baselines would improve; I did not measure that. Pick is AutoMA's weakest
task: the policy sometimes closes the gripper a step early, and the expert never shows how
to recover from that.

## What is confirmed and what is my guess

From the AutoMA abstract and project-page summary:
- An LLM designs the hierarchical modules, and a VLM generates the supervision signals for each module.
- The modules sit in a transformer modularised by supervised attention, described as slot-attention-style.
- The context is distilled into the policy, so large models are not queried at inference.
- The baseline is ModAttn, the same kind of architecture trained without the rich context. Evaluation used six simulated and real tasks.

From ModAttn (CoRL 2022), which this demo follows where AutoMA's details were not available:
- The module cascade: language → object patch → object position → end-effector → displacement → control.
- Trainable "register slot" tokens and binary patch labels for attention targets.
- Predicting a chunk of future goals.

My own choices, which may differ from AutoMA:
- **The JSON design language** (`attend` / `output` / `{object}` slots) and its validator.
- **Attention loss.** ModAttn uses `(1 - Σ_target a)²`; that version is still available as `att_loss="mse"`. Here it trained very slowly, and it let LANG meet its label by attending to "cube" alone, which dropped the colour. The default is cross-entropy toward a uniform distribution over the labelled keys.
- **Inductive biases.** Image-patch keys carry content only, with position in the values, and the xy heads use a spatial soft-argmax. All variants share them.
- **Colour-swap augmentation.** Object colours are permuted consistently in pixels and words, which is exact in this renderer. Without it, the policies memorised which colour sat where in the 200 training scenes instead of grounding colour words.
- **The VLM is mocked.** `MockVLM` reads simulator state and adds box jitter (σ = 1.2 cm), 5% misses and 3% confusions with a same-shape object. Only `MockVLM.detect(state, query) → box` needs replacing to plug in a real open-vocabulary detector or VLM.
- **4 tasks instead of the paper's 6**, and no real robot.

## Quick start

```bash
pip install -r requirements.txt

# full comparison: design -> VLM labels -> train 3 variants -> evaluate (20–45 min on 4 CPU threads, depending on machine load)
python scripts/run_experiment.py

# quick smoke run (about a minute)
python scripts/run_experiment.py --demos 5 --epochs 2 --eval 5 --out /tmp/smoke

# where does each module look? (PNG + GIF)
python scripts/visualize.py --ckpt results/automa_s0.pt --compare results/outputs_only_s0.pt \
    --task place --seed 4 --png docs/attention.png --gif docs/rollout.gif

# let Claude write the module design instead of the offline one (needs an Anthropic API key)
python scripts/run_experiment.py --design claude

python -m pytest -q tests
```

The `--design claude` path calls `claude-opus-5-5` once, with server-side refusal fallbacks
enabled. It checks the returned JSON with the same validator before training. It was not run
when these results were produced, so the table uses the offline design.

## Layout

```
automa/
  env.py      2-D tabletop, rendering, scripted expert
  design.py   step 1: LLM module design (offline / Claude backends), validator, instruction parser
  vlm.py      step 2: mock open-vocabulary detector, box -> patch mask
  data.py     demo collection and per-module attention/output labels
  model.py    step 3: modular-attention policy and losses
  train.py    training (with colour-swap augmentation), rollout, evaluation, probes
scripts/      run_experiment.py, visualize.py
results/      design.json, results.json, checkpoints of the three variants
tests/        unit tests (expert, design validation, labels, model masking, augmentation)
```
