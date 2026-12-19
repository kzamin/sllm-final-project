# SLLM Final Project: Scaling Synthetic Data Generation

> **Course:** COMS E6998 008 Scaling LLMs: Systems, Optimization, and Emerging Paradigms, Columbia University
> **Semester:** Fall 2026
> **Instructor:** Dr. Kaoutar El Maghraoui

---

## Team

- **Team ID:** T12
- **Theme:** Test-Time Compute
- **Members:**
  - Arnav Mahajan (am6442, GitHub: [@kzamin])



## Links

| Item | Link |
| --- | --- |
| Repository | https://github.com/kzamin/sllm-final-project |
| Final paper | [`deliverables/T12_SLLM_Final_Paper.pdf`](deliverables/T12_SLLM_Final_Paper.pdf) |
| Final presentation | [`deliverables/T12_SLLM_Final_Presentation.pptx`](deliverables/T12_SLLM_Final_Presentation.pptx) |
| Experiment tracking | [W&B project `sllm-final-project`](https://forge.coreweave.com/wandb/kzaminm/sllm-final-project) |

---

## 1. Theme and questions

Training a small math model spends most of the budget on generating synthetic solutions, not on the fine-tune. The usual choice is the strongest generator the budget can buy. Bansal et al. (2024), *Smaller, Weaker, Yet Better*, argue the opposite: at matched compute, more samples from a weaker model can beat fewer samples from a stronger one. We repeat that comparison with Qwen3.5 models that fit on one 24 GB GPU, and we measure what “matched compute” means once the serving stack is included.

The questions are:

- At a FLOP-matched budget, does answer-filtered data from Qwen3.5-2B train a 0.8B student better than data from Qwen3.5-9B, on MATH-500?
- Do coverage, diversity, and the false-positive rate move the same way as in the paper?
- On one L4, is a FLOP match the same as a GPU-hour match, and do FP8 or 4-bit weights change that?

**Changes since the proposal:** The October proposal used a 4B student, GSM8K as well as MATH, an A10, and a verifier that would grade reasoning steps. The midpoint run used Qwen3-1.7B. It already scored 42.6% on MATH-500, above the 2B teacher at 36.0%, and fine-tuning lowered its score, so the student had no room to learn from the weaker teacher. The final study uses Qwen3.5-0.8B, MATH only, one L4, and a final-answer filter. Few-shot evaluation and the serving measurements were added. The verifier arm was not run.

## 2. Map of the field

| Category | Problem it addresses | Core papers |
| --- | --- | --- |
| Compute-matched sampling | Equal sample counts favor the stronger model, even when a weaker model could have written several solutions for the same compute | Bansal et al. 2024; Snell et al. 2024 |
| Rejection sampling | Most sampled traces are wrong; keep the ones whose final answer matches the label and fine-tune on those | Zelikman et al. 2022 (STaR); Yuan et al. 2023 |
| LLM-as-judge | A correct final answer can still hide a bad proof | Zheng et al. 2023; Yuan et al. 2024 |
| Verifier filtering | Grade the steps, not only the boxed answer | Zhang et al. 2024 (proposed; not run) |
| Serving and number formats | Batch size, the KV cache, and precision decide how many samples an hour on one GPU actually buys | Kwon et al. 2023 (vLLM); Zheng et al. 2024 (SGLang); Frantar et al. 2023 (GPTQ); Leviathan et al. 2023 (speculative decoding) |

## 3. Methods and setup

| Method | Category | Why we chose it | Implementation and version |
| --- | --- | --- | --- |
| Baseline: untuned Qwen3.5-0.8B-Base | n/a | The student before any synthetic data. The 1.7B model was already stronger than the 2B teacher. | Hugging Face checkpoint, scored in vLLM 0.33.0, BF16 |
| Weak-but-cheap (WC): 2B generator, 29 samples per problem, answer filter, full fine-tune | Compute-matched sampling | Weaker model, more draws. 29/7 matches the parameter ratio 7.94B/1.88B. | Qwen3.5-2B-Base; sampling in vLLM 0.33.0; SFT in TRL 1.18.0 |
| Strong-but-expensive (SE): 9B generator, 7 samples per problem, same filter and fine-tune | Compute-matched sampling | Stronger model, fewer draws, same estimated FLOPs as WC | Qwen3.5-9B-Base; same stack as WC |
| Serving stack: engines, speculative decoding, FP8 / INT4 / FP4 | Serving | A FLOP ratio ignores the server. These runs price an hour on the L4. No student was trained on this data. | vLLM 0.33.0; SGLang 1.0.0; TensorRT-LLM 1.3.0; GPTQ INT4 via llmcompressor 0.15.0 (group size 128) |

Two single-seed controls sit beside the main comparison. WC trained on 7 samples per problem (sample-matched with SE), and SE trained on 4 samples per problem (the count equal L4 hours buy at BF16 defaults).

Every accuracy number uses the same setup:

- **Model:** Student Qwen3.5-0.8B-Base (0.75B), full BF16 fine-tune. Generators Qwen3.5-2B-Base (1.88B) and Qwen3.5-9B-Base (7.94B), weights frozen.
- **Data or benchmark:** 1,000 problems from the MATH training split. Test set is MATH-500 (Lightman et al.), greedy, one sample. Headline prompt is the Minerva 4-shot prompt; 0-shot, 1-shot, and 2-shot are reported too.
- **Software:** Python 3.12, vLLM 0.33.0, TRL 1.18.0, Transformers from that vLLM install. Grading uses `math-verify` (symbolic equality, then a normalized string match).
- **Hardware:** One NVIDIA L4 (24 GB) on a `g2-standard-8` VM in `us-central1` (experiments 16–18 ran on the same machine type in `europe-west3`). On-demand price used for dollar figures: $0.854 per GPU-hour. Some jobs ran on Spot after on-demand capacity ran out.
- **Fixed settings:** Sampling at temperature 0.7, top-k 3, 1,024-token cap, duplicates kept. Training is 1,000 steps, per-device batch 4, gradient accumulation 4 (effective batch 16), cosine schedule, warmup 0.03, learning rate 1e-5, sequence length 1,024, gradient checkpointing. The reported checkpoint is the final one.
- **Samples and seeds:** Seeds 0–3 reshuffle one sampling draw. They do not draw new solutions, so the intervals leave out sampling variance. Accuracy intervals are a two-level bootstrap, 10,000 resamples, over the 500 test problems and then over runs. A difference counts only when the 95% interval excludes zero and every run of one arm beats every run of the other.
- **Metrics:** MATH-500 greedy accuracy; coverage (problems with at least one correct solution); diversity (distinct correct solutions per problem); false-positive rate on answer-correct traces; output tokens/s, time to first token, peak GPU memory, and dollars per correct answer for the serving runs.
- **Compute used:** Generating the 1,000-problem pools at BF16 defaults took 1.01 GPU-hours (WC) and 1.81 GPU-hours (SE). Experiments 8, 9, and 10 took about 9, 7.8, and 8 GPU-hours. Earlier sampling and training jobs are logged per job under `runs/e6_*` through `runs/e10_*` and are not folded into those three totals. Across all 18 experiments the total is about 85 GPU-hours.

## 4. Results

MATH-500 greedy accuracy, percent. Four-shot means use four seeds. The untuned row is one run.

| Method | 4-shot accuracy (%) | vs. the other trained student | Source |
| --- | --- | --- | --- |
| Untuned 0.8B | 23.8 | WC is +4.8 points over untuned, 95% interval [+1.4, +8.5] | `runs/e6_*`, VM re-eval |
| WC (2B data, 29 samples) | 28.6 | +1.7 vs. SE, [−1.6, +5.0] | `runs/e6_*`–`runs/e9_*`, seeds 0–3 |
| SE (9B data, 7 samples) | 26.8 | every WC seed is above every SE seed; closest pair differs by 0.2 | same runs |

Four-shot seeds: WC 27.6, 29.0, 29.8, 27.8 and SE 26.4, 27.4, 26.2, 27.4. One-shot is WC 28.0 vs. SE 26.2 (+1.8, [−1.5, +5.0]). Two-shot is +0.1. Zero-shot is −0.5. The same recipe at the other prompts does not separate the two students.

On the training pools (one draw, 1,000 problems): coverage 72.8% (WC) vs. 71.8% (SE); diversity 8.20 vs. 3.27 distinct correct solutions per problem (2.5×); per-sample accuracy still favors the 9B, 46.9% vs. 28.7%. Kept rows: 8,322 WC and 3,282 SE. At an equal count of 7 samples, WC coverage falls to 57.3% and SE stays at 71.8%.

Generator throughput on the same L4, at each format’s best in-flight level. Accuracy here is the generator on 250 MATH training problems, four samples, paired with BF16. “No change” means the 95% interval includes zero.

| Model | Format | Output tok/s | Accuracy (%) | vs. BF16 |
| --- | --- | --- | --- | --- |
| 2B | BF16 | 2,671 | 28.6 | reference |
| 2B | FP8 | 2,744 | 28.4 | +0.1, no change |
| 2B | INT4 | 2,762 | 24.8 | −3.8, [−6.5, −1.1] |
| 9B | BF16 | 204 | 46.4 | reference |
| 9B | FP8 | 769 | 45.9 | −0.7, no change |
| 9B | INT4 | 849 | 46.2 | +1.5, no change |

**How we measured:** Evaluation is greedy (temperature 0), one sample, max 1,024 tokens, in vLLM 0.33 BF16. The student intervals are the 2.5 and 97.5 percentiles of a 10,000-draw two-level bootstrap. Differences inside the interval count as no measurable difference. Serving rates come from a fixed request mix; differences of a few percent are inside run noise.

**Quality check:** The training filter and the MATH-500 score use the same grader, which reads the final answer and not the proof. A local `gpt-oss-20b` judge (three passes, temperature 1) scored 500 answer-correct training solutions per arm. Level-balanced false-positive rates are 17.2% (WC) and 11.2% (SE), a gap of +6.1 points, [+1.8, +10.6]. The judge flagged all 100 known-bad controls. Those controls have wrong answers, and the human sheet of the same items was not filled in, so the rate is a comparison under one judge. On the students’ own correct MATH-500 answers the gap flips sign and the interval includes zero (WC 12.1%, SE 15.2%). For the serving formats, a second BF16 greedy run agrees with the first on all 250 strings. Exact agreement with BF16 falls to 22% (9B FP8) and 13% (9B INT4), so a format can keep sampled accuracy inside the interval and still change the text.

**Compared with the papers:**

| Method | Paper reports | We measured | Why they agree or differ |
| --- | --- | --- | --- |
| WC vs. SE student | About +5.8% relative pass@1 for a Gemma 7B student, zero-shot, high MATH budget | +6.3% relative at 4-shot (28.6 vs. 26.8). Interval includes zero. Zero-shot gap is −0.5. | Same direction and about the same size at 4-shot. Their evaluation setting does not show it here. Smaller models, 1,000 problems, a fixed learning rate of 1e-5, and the final checkpoint. |
| Diversity | About +125% relative (~2.25×) at the high budget | 2.5× (8.20 vs. 3.27) | Agrees. The curves do not cross once WC is allowed more samples. |
| Coverage | About +6% relative | +1.4% relative (72.8 vs. 71.8) | Same sign, much smaller, and this is one draw with no interval. |
| False-positive rate | About +7 points, Gemini 1.5 Pro plus a human check | +6.1 points, local 20B judge, no human labels | Size matches. The judge is unvalidated. |
| Serving | Not in Bansal et al. The match is FLOPs, about 3 WC samples per SE sample. | At BF16 defaults one GPU-hour buys 7.4 WC samples per SE sample. Fastest FP8 settings move that to about 3.2. INT4 speeds the 9B about 4× (849 vs. 204 tok/s). | The 9B is memory-bound on this card until the weights shrink. vLLM was the fastest engine we ran; SGLang reached 0.80–0.90× of vLLM on the 2B once per-request seeds were removed. MTP-1 speculative decoding added 8–19% on the 2B at large batch; on the 9B it was faster on FP8 and slower on BF16 when little KV-cache memory was left. |

**Main finding:** Weak-model data beats no fine-tuning: 28.6% vs. 23.8% four-shot, and that gap is supported. The weak-vs-strong student gap is +1.7 points and is not. The data is clearer than the students: 2.5× as many distinct correct solutions from the 2B, coverage almost tied, and a +6.1 point false-positive gap. On this L4 the hardware match is 7.4 weak samples per strong sample at BF16, and about 3.2 once the 9B runs in FP8 at a larger batch.

## 5. Discussion

The data result and the student result are not equally strong. Coverage, diversity, and the training-set false-positive gap point the same way as Bansal et al., and the diversity and false-positive gaps are large enough to see on this sample. The student gap is +1.7 points, and the 95% interval includes zero. Adding a fourth seed narrowed the half-width only from about 3.6 points to 3.3.

The recipe checks close two particular explanations. SE sees its data for about 4.9 epochs and WC for about 1.9, at a learning rate ten times the top of the paper’s grid. Picking an earlier checkpoint on seed 3 (step 200 for WC, step 400 for SE) left a +0.4 point gap. Cutting WC from 29 samples to 7, one seed, landed inside the SE range (27.6 four-shot) and did not reproduce the paper’s sharper claim that sample-matched WC loses. Both checks are one seed.

The serving result does not depend on that uncertainty. At BF16 defaults the L4 sells weak-model samples more cheaply than the FLOP ratio says, because the 9B model is memory-bound: the KV cache holds only a handful of long sequences. FP8 and INT4 remove most of that penalty for the 9B (about 3–4× tokens/s) and buy only 3–4% on the 2B, which is already compute-bound. INT4 and FP4 lower 2B accuracy (−3.8 and −10.1 points). Greedy text is not preserved in any reduced format. A student trained on 9B FP8 or INT4 data was not run.

vLLM was the fastest stack. TensorRT-LLM served the 2B at about 0.76× a vLLM control and the 9B BF16 load did not fit. SGLang first looked about 2× slower than vLLM. Profiling (experiments 16 and 18) traced most of that to our benchmark client, which sent a per-request seed; SGLang 1.0 handles seeded requests with a slow sampler that sorts the whole vocabulary every step. Without seeds, SGLang reaches 0.80–0.90× of vLLM on the 2B, and on the 9B it is still capped at about 10 running requests by memory. MTP-1 speculative decoding added only 8–19% on the 2B at large batch. On the 9B in BF16 it was slower at 16–32 in flight despite acceptance around 0.93. Experiment 17 found that this slowdown tracks how much memory is left for the KV cache: on FP8, where the cache has far more room, MTP-1 was 39–51% faster. That is one run per setting, so it is evidence rather than proof. Even so, plain FP8 decoding at 128 in flight beats the best MTP-1 setting, so speculation stays off for bulk generation.

What the midpoint already showed, and the final setup was built to avoid: a student that outscores its weak teacher does not gain from that teacher’s traces. Qwen3-1.7B fell from 46.2% to 39.8% (WC) and 43.8% (SE) zero-shot on a 50-problem pilot. The 0.8B student is the largest one we could fully fine-tune at sequence length 1,024 in 24 GB.

Still open: the seeds reshuffle one draw, the learning rate was not the paper’s grid, the verifier from the proposal was not built, and the false-positive judge has no human labels.

![Coverage and diversity on the 1,000 training problems. The horizontal axis is samples times generator parameters.](deliverables/figures/coverage_diversity.png)

Per-seed MATH-500 scores, including the two single-seed controls, are in [`deliverables/figures/e9_seeds.png`](deliverables/figures/e9_seeds.png).

## 6. Repository layout

```
.
├── readme.md
├── requirements.txt        # CPU deps for tests and data prep
├── configs/                # one YAML per experiment (exp06–exp10 are the reported runs)
├── scripts/                # bootstrap, the run loop, benches, result tables
├── sllm/                   # sampling, filtering, training, grading, reports
├── tests/
└── deliverables/           # paper, slides, figures
```

`requirements.txt` does not install vLLM or TRL. `scripts/bootstrap.sh` does, on the GPU machine, and pins vLLM 0.33.0 so torch is not upgraded out from under it. Model weights and run logs are not in the repo. Weights come from Hugging Face at run time. Logs, pools, and checkpoints from the reported jobs are in `gs://scaling-llms-513902-sllm/` under `runs/e6_*` through `runs/e10_*`.

## 7. How to reproduce

CPU tests (grading, config planning, result-table code):

```bash
git clone https://github.com/kzamin/sllm-final-project.git
cd sllm-final-project
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest
```

The GPU stack is installed on the machine that runs the jobs:

```bash
bash scripts/bootstrap.sh
export SLLM_CONFIG=configs/exp09.yaml   # fourth seed, checkpoint check, sample-matched WC, GPU-hour-matched SE
bash scripts/run_midpoint.sh
```

`run_midpoint.sh` walks the config and runs each stage in its own process (`sllm.data`, `sllm.sample`, `sllm.build_sft`, `sllm.train`, and the bench and false-positive stages when the config has them). A finished job is skipped when its marker is already in the bucket, so a re-run continues and does not overwrite earlier outputs. From a laptop that can reach the course VM:

```bash
scripts/gcp_start.sh configs/exp09.yaml
scripts/gcp_start.sh --status
```

**Requirements:** Python 3.12, the CUDA build that ships with vLLM 0.33.0, and a GPU with 24 GB. The 9B model in BF16 leaves little KV cache; the reported 9B sampling used `gpu_memory_utilization: 0.92` and a small in-flight cap.

**Main result:** The four-shot table in Section 4 is experiments 6, 7, and 9 (`configs/exp06.yaml`, `configs/exp07.yaml`, `configs/exp09.yaml`). One training seed of one arm is about an hour. Generating the 1,000-problem pools at BF16 defaults is about 2.8 GPU-hours. Experiment 9 took about 7.8 GPU-hours on one L4. The serving numbers are `configs/exp08.yaml` and `configs/exp10.yaml` (about 9 and 8 GPU-hours).

**Large files and checkpoints:** Qwen3.5-0.8B-Base, Qwen3.5-2B-Base, and Qwen3.5-9B-Base from Hugging Face. Not committed. MATH is downloaded by the data stage.

## 8. AI tool use

| Tool | What we used it for | Where | How we checked it |
| --- | --- | --- | --- |
| Claude Sonnet / Grok Opus | Coding | All code | Testing, Code Review on Key Pieces |
| Claude Sonnet | Experiment Runner - I would design experiments my self and then tell Sonnet to run autonomously and fix issues and raise code change as needed  | Experiments 1 to 15 | Reviewing experiment results |
| Neon / Grok / Claude | Text Drafter Or Review | Used AI to either review my text artifacts such as powerpoints / artifacts or used it to create rough drafts for me to review and build upon. | Deliverables | Reviewed all text output from AI models and modified as needed. For artifacts like Slides, I wrote a script first + slide show in google docs and told AI to make a powerpoint that formatted my words better + pull results to create diagram. All AI text was reviewed. |


## 9. License and citation

This repository has no license file.

```bibtex
@misc{t122026sllm,
  title  = {Scaling Synthetic Data Generation},
  author = {Mahajan, Arnav},
  year   = {2026},
  note   = {SLLM Fall 2026 Final Project, Columbia University},
  url    = {https://github.com/kzamin/sllm-final-project}
}
```
