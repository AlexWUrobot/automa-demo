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

---

# 中文說明

這是論文 **AutoMA: Automated Modular Attention enables Context-Rich Imitation Learning using Foundation Models**
（Yifan Zhou、Xiao Liu、Quan Vuong、Heni Ben Amor）的非官方示範實作，僅供學習，並非作者的程式碼。
撰寫本 repo 時（2026 年 12 月），論文的專案頁面與 PDF 都已無法開啟（404），因此實作依據論文摘要以及前作
**ModAttn**（[Zhou et al., CoRL 2022, arXiv:2212.04573](https://arxiv.org/abs/2212.04573)）重建。
哪些是論文確定的內容、哪些是我自己的選擇，列在下方「確定與推測」一節。

## 論文要解決的問題

直接從影像與語言對應到動作的模仿學習（imitation learning）策略，需要大量示範資料，而且容易學到捷徑
（例如記住物體在訓練場景中的位置，而不是理解「紅色方塊」指的是哪一個）。
前作 ModAttn 把策略拆成多個模組（例如「找出目標物體」、「找出夾爪」），並 **監督每個模組的注意力**，
強迫網路真正計算這些中間步驟。但這需要人工設計模組，還要人工標註每一幀的監督訊號，難以擴展到新任務。

## 論文的主要貢獻

1. **由 LLM 自動設計模組階層**
   - 給定任務描述，大型語言模型（LLM）自動寫出策略的模組結構：有哪些模組、每個模組的輸入、
     應該注意什麼、要輸出什麼（例如物體位置、夾爪到目標的位移、最終動作）。
   - 取代了 ModAttn 中需要人類專家手動設計模組的步驟。

2. **由 VLM 自動產生每個模組的監督訊號**
   - 視覺語言模型（VLM）／開放詞彙偵測器對每一幀示範影像進行定位（例如找出「red cube」、「bowl」、
     「robot gripper」），產生各模組的注意力目標與輸出標籤。
   - 不再需要人工逐幀標註，讓「上下文豐富」（context-rich）的監督可以低成本地擴展。

3. **模組化注意力 Transformer（類似 slot attention）**
   - 每個模組對應一個查詢 token，依 LLM 設計的順序執行，透過 **監督式注意力** 被限制只看該看的影像區塊、
     詞語或前面模組的輸出，形成可解釋的資訊流。
   - 每個模組都可以被檢查：它在看哪裡、輸出的中間量是否正確，方便除錯與理解策略行為。

4. **將基礎模型的知識蒸餾進小型策略**
   - LLM 與 VLM 只在訓練前使用；部署時只執行這個小型策略，**推論時不需呼叫任何大型模型**，速度快、成本低。
   - 論文在六個模擬與真實機器人任務上，與相同架構但沒有豐富上下文監督的 ModAttn 基線比較，
     AutoMA 表現更好。

**為什麼有價值**：它把「模組化、可解釋的模仿學習」中最昂貴的兩個人工步驟（設計模組、標註監督）
都交給基礎模型自動完成，同時保留小模型部署的效率，讓結構化的模仿學習可以擴展到更多任務。

## 本 repo 對應的實作

| 步驟 | 內容 | 程式碼 |
|---|---|---|
| 1. LLM 設計模組 | 以 JSON 描述模組（`inputs`、`attend`、`output`），並驗證為 DAG；有離線版本與 Claude 版本 | `automa/design.py` |
| 2. VLM 標註示範 | 對每個模組的查詢產生邊界框，轉成影像區塊注意力目標與 xy／位移標籤；偵測失敗時該幀不計該項損失 | `automa/vlm.py`、`automa/data.py` |
| 3. 模組化注意力策略 | 每個模組一個 slot token，注意 `[64 個影像區塊 \| 詞語 \| 本體感知 \| 前面的模組]`，後面的模組被遮蔽；CONTROL 輸出 4 步動作序列 | `automa/model.py` |
| 4. 訓練 | 行為克隆 + 監督式注意力 + 各模組輸出損失 | `automa/train.py` |
| 5. 部署 | 只執行小型策略，不呼叫 LLM／VLM | `automa/train.py` 中的 `rollout()` |

環境是 48×48 像素的 2D 桌面，每個場景有三個彩色物體（方塊或球、5 種顏色）、一個碗和夾爪，
包含四類任務：reach（觸碰）、pick（拿起）、place（放進碗裡）、push（推進碗裡），每個場景都有干擾物體。

## 實驗結果

每個任務 50 條示範、訓練 40 個 epoch，每個任務在 50 個未見過的場景上評估。三個變體使用 **完全相同的網路**，
只有損失函數不同：

| 變體 | 監督 | reach | pick | place | push | **平均** |
|---|---|---|---|---|---|---|
| **AutoMA** | 動作 + VLM 注意力 + VLM 模組輸出 | 68% | 42% | 88% | 66% | **66%** |
| 只有輸出（消融） | 動作 + VLM 模組輸出 | 12% | 2% | 4% | 2% | 5% |
| 端到端基線 | 只有動作 | 0% | 0% | 0% | 0% | 0% |

在 AutoMA 中，每個模組有 87–100% 的注意力落在標註的區塊上，OBJECT 模組定位目標物體的誤差為 3.1 cm；
沒有注意力監督時誤差為 13.7 cm，常常選錯三個物體中的一個，因為沒有東西強迫顏色詞被正確對應。

**請謹慎解讀這些數字**：只有一個訓練種子、環境很簡化、資料量很小，而且 VLM 是模擬的。
差距很大的部分原因是每個任務 50 條示範對基線來說太少，無法自行學會顏色對應；資料更多時基線應會改善，但我沒有測量。

## 確定與推測

論文摘要與專案頁面可確認的：
- LLM 設計階層式模組，VLM 為每個模組產生監督訊號。
- 模組位於以監督式注意力模組化的 Transformer 中（類似 slot attention）。
- 上下文被蒸餾進策略，推論時不查詢大型模型。
- 基線為 ModAttn，論文使用六個模擬與真實任務。

本 repo 自己的選擇（可能與 AutoMA 不同）：
- **JSON 模組設計語言** 與驗證器。
- **注意力損失**：預設使用對標註區塊均勻分布的交叉熵；ModAttn 的 `(1 - Σ a)²` 仍可用 `att_loss="mse"` 選擇，
  但在這裡訓練很慢，且讓 LANG 模組只注意「cube」而忽略顏色詞。
- **歸納偏置**：影像區塊的 key 只含內容、位置放在 value；xy 輸出使用空間 soft-argmax。所有變體共用。
- **顏色置換資料增強**：同時在像素與詞語中一致地交換物體顏色，避免策略記住訓練場景中顏色的位置。
- **VLM 是模擬的**：`MockVLM` 讀取模擬器狀態並加入框位抖動（σ = 1.2 cm）、5% 漏偵測與 3% 混淆；
  只要替換 `MockVLM.detect(state, query) → box` 就能接上真正的開放詞彙偵測器或 VLM。
- **4 個任務而非論文的 6 個**，也沒有真實機器人。
- `--design claude`（讓 Claude 撰寫模組設計）在產生上述結果時沒有執行過，表格使用的是離線設計。

## 快速開始

```bash
pip install -r requirements.txt

python scripts/run_experiment.py                                   # 完整比較（4 個 CPU 執行緒約 20–45 分鐘）
python scripts/run_experiment.py --demos 5 --epochs 2 --eval 5 --out /tmp/smoke   # 快速測試（約 1 分鐘）
python scripts/visualize.py --ckpt results/automa_s0.pt --compare results/outputs_only_s0.pt \
    --task place --seed 4 --png docs/attention.png --gif docs/rollout.gif        # 各模組在看哪裡
python scripts/run_experiment.py --design claude                   # 由 Claude 設計模組（需要 Anthropic API key）
python -m pytest -q tests
```
