# Resolution-Equivariant Guidance (REG)

**A training-free guidance rule that lets text-to-image diffusion transformers sample at 3 to 6 times their training resolution with the guidance weight they were trained for.**

Research in progress (started October 2026); a manuscript is in preparation for ICML 2027. Every number on this page comes from a CSV in [results/](results/), and every image from a job file in [jobs/](jobs/).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/quality_vs_resolution_dark.svg">
  <img src="assets/quality_vs_resolution_light.svg" alt="Line chart of HPSv2 score against output resolution on Lumina-Image 2.0. Plain CFG at the native weight falls from 31.8 at 1K to 8.2 at 5K. Plain CFG with the weight re-tuned at each size falls to 22.3 at 5K. REG at the native weight stays between 31.1 and 30.0 from 3K to 5K." width="800">
</picture>

<img src="assets/gallery_4k_6k.jpg" alt="Three prompts (a portrait, a figure balancing on a beam above clouds, a night street) sampled from Lumina-Image 2.0 at 4K and 6K. Plain CFG at weight 4 is washed out at 4K; plain CFG at weight 16 recovers the subject at 4K with heavy contrast and loses it at 6K; REG at weight 4 keeps the subject at both sizes." width="800">

*Lumina-Image 2.0 (trained at 1K) sampled at 4K and 6K, same prompt and seed along each row. These three prompts were picked to illustrate the pattern; an [uncurated gallery](#uncurated-samples-and-failure-cases) chosen by rule is further down.*

| | |
|---|---|
| **Models** | Lumina-Image 2.0 (2.6 B parameters, trained at 1024²), Qwen-Image (20 B, native side 1328) |
| **Output sizes** | 3K, 4K, 5K and 6K (up to 6144 × 6144 on one 32 GB GPU) |
| **Evaluation** | 100 prompts per size with paired bootstrap intervals, plus GenEval (553 prompts) and DrawBench (200 prompts) |
| **Training** | None. REG changes only how the guidance update is assembled at sampling time |
| **Cost** | +4 % time at 3K, +14 % at 4K and +11 % at 5K over plain guidance, same peak memory |

## Contents

- [Summary](#summary)
- [The finding: the native guidance weight does not extrapolate](#the-finding-the-native-guidance-weight-does-not-extrapolate)
- [The method](#the-method)
- [Results](#results)
  - [Main comparison](#main-comparison)
  - [Ablation](#ablation)
  - [Prompt adherence: GenEval and DrawBench](#prompt-adherence-geneval-and-drawbench)
  - [Other guidance methods at 4K](#other-guidance-methods-at-4k)
  - [Where REG does not win: cascades and upscaling](#where-reg-does-not-win-cascades-and-upscaling)
  - [Robustness](#robustness)
  - [Cost](#cost)
- [Uncurated samples and failure cases](#uncurated-samples-and-failure-cases)
- [Evaluation protocol](#evaluation-protocol)
- [Limitations](#limitations)
- [Repository](#repository)
- [Running it](#running-it)

## Summary

- **Problem.** Image models such as Lumina-Image 2.0 and Qwen-Image are trained at about 1K. Recent methods (dynamic NTK, YaRN, DyPE) adjust the positional encoding so the same model can generate 2K to 4K images, but they leave *guidance* at its training-resolution setting. Classifier-free guidance (CFG) is the control that decides how strongly the image follows the prompt.
- **Finding.** That setting stops working as resolution grows. At the native weight, quality falls from 31.8 HPSv2 at 1K to 13.9 at 4K and 8.2 at 5K. Raising the weight fourfold recovers only part of the loss, and at 6K the re-tuned weight has collapsed too.
- **Diagnosis.** The error sits in the coarse, layout-level part of the model's prediction, and it is the same in the prompted and unprompted branches. Guidance amplifies the difference between those branches, so it cannot remove an error they share.
- **Method.** REG takes that coarse part from a cheap extra pass at the training resolution, where the model is reliable, and keeps the fine detail from the full-resolution pass. Nothing is trained and nothing is tuned per resolution.
- **Result.** With the unchanged native weight, REG holds 29 to 31 HPSv2 from 3K to 6K on Lumina-Image 2.0 and is above the best re-tuned plain weight at every size, by +1.4 at 3K up to +15.2 at 6K (paired, 100 prompts).
- **Where it does not win.** Two-stage cascades that start from a 1K image (hires fix, HiFlow) score 0.6 to 1.1 HPSv2 *above* REG at 4K on the downscaled preference scorers, with a tenth to a third of its native-scale detail. Which a viewer prefers at full resolution is not settled; see [that section](#where-reg-does-not-win-cascades-and-upscaling).

## The finding: the native guidance weight does not extrapolate

<img src="assets/weight_curve.png" alt="Three panels of HPSv2 against guidance weight at 3K, 4K and 5K. The plain CFG curve needs a weight near 16 to peak and stays below the near-native reference curve; the anchored and full REG curves are flat across weights and close to the reference." width="800">

*HPSv2 against the guidance weight on Lumina-Image 2.0 at 3K, 4K and 5K (bands: 95 % intervals over prompts). Plain CFG (grey) needs a four times larger weight at 4K than at 1K and still falls short of the dashed reference (plain CFG at 2K, where the model is near native). With the native anchor (blue) and the full REG rule (red), every weight behaves as it does at the native resolution.*

At the training resolution the weight hardly matters: every weight from 5 to 12 is within 0.2 HPSv2. Above it the weight is decisive, and the best value moves from 4 to 16. A first guess is that the guidance signal is simply too weak at high resolution. The measurements say otherwise:

<img src="assets/diagnosis.png" alt="Three panels. (a) The relative size of the guidance difference in the native band is the same at every output size. (b) HPSv2 of plain CFG at the native weight collapses with size. (c) A replacement experiment at 4K: taking the coarse band of the guidance difference from a native pass is worse than plain CFG, while taking the coarse band of the base prediction from a native pass recovers the score." width="800">

*(a) The relative size of the guidance difference in the band a native image can represent is the same at every output size (median over sampling steps, 6 prompts), so the native weight does not under-guide. (b) Plain CFG at that weight collapses anyway. (c) A replacement experiment at 4K on 6 pilot prompts: replacing the coarse band of the guidance difference with one from a native-resolution pass makes things worse, while replacing the coarse band of the **base prediction** recovers the score.*

The deficit is therefore in the base prediction at coarse scales, shared by the conditional and unconditional branches. A larger weight can only amplify the difference between the branches, which is why re-tuning helps partially and then stops helping.

## The method

<img src="assets/method.png" alt="Diagram of one REG step at 4K. The noisy 4K latent is average-pooled to 2K and to 1K. The model is run at all three sizes. The 1K pass supplies frequencies below the native limit, the 2K pass the next octave, and the 4K pass only the top octave. The guidance part uses the native weight below the native limit and three times that weight above it." width="800">

*One REG step at 4K (r = 4). Each pass supplies the frequency band in which it is closest to its training distribution.*

Let *r* be the ratio of output size to training size and σ the current noise level. At each denoising step:

1. **Native anchor.** Average-pool the noisy latent by *r*. Pooling averages *r*² noise samples, so the result is a valid training-resolution sample at a lower noise level that is known exactly:

   ```math
   \sigma' = \frac{\sigma / r}{(1 - \sigma) + \sigma / r}
   ```

   The model is run on that sample (1/*r*² of the tokens, so it is cheap), and the band of frequencies a training-resolution image can represent is taken from this pass, for both the base prediction and the guidance difference.
2. **Octave pyramid.** Further passes at half the output size, a quarter, and so on, are added while they are still at least twice the training size. Each supplies the band between its own limit and the next coarser one.
3. **Super-native band.** Frequencies above the training-resolution limit, which the model never saw in training, get three times the guidance weight.

The guidance weight is the one the model already uses at its training resolution. At *r* = 1 the method reduces to plain CFG bit for bit. The single-anchor case is equivalent to Upsample Guidance ([arXiv:2404.01709](https://arxiv.org/abs/2404.01709)) in flow-matching form; this project contributes the diagnosis, the pyramid, the super-native term, and the evaluation on transformers with rotary position encoding. REG runs on top of a position-encoding extrapolation (dynamic NTK or YaRN, as in DyPE, [arXiv:2510.20766](https://arxiv.org/abs/2510.20766)); it replaces neither. The implementation is about 150 lines: [reg/guidance/anchor.py](reg/guidance/anchor.py).

## Results

Conventions for every table: HPSv2.1 and CLIP score are ×100; higher is better except for patch-KID. Each comparison uses the same prompts and seeds for all of its rows. Brackets are 95 % bootstrap intervals over prompts of the *paired* difference. "Best weight" is the best plain-CFG weight in the sweep at that size, which was 16 from 3K up. REG always uses the native weight, 4. Definitions are in [Evaluation protocol](#evaluation-protocol).

### Main comparison

<img src="assets/scaling.png" alt="Two panels. (a) HPSv2 against output size from 1K to 6K for plain CFG at weight 4, plain CFG at the best weight, and REG. (b) The paired difference between REG and the best plain weight, growing from +1.4 at 3K to +15.2 at 6K, with interval bars." width="800">

*(a) HPSv2 from the training resolution to 6K. (b) Paired difference between REG and the best plain weight on the same 100 prompts and seeds.*

| Model, size | Method | n | HPSv2 | ImageReward | CLIP | patch-KID ↓ | Duplicated subject ↓ | REG − row, HPSv2 [95 % CI] |
|---|---|---|---|---|---|---|---|---|
| Lumina-Image 2.0, 3K | plain CFG, w = 4 | 100 | 22.0 | 0.07 | 34.2 | 0.050 | 8 % | +9.0 [7.9, 10.2] |
| | plain CFG, w = 16 | 100 | 29.7 | 1.20 | 36.8 | 0.015 | 6 % | +1.4 [1.0, 1.8] |
| | **REG, w = 4** | 100 | **31.1** | **1.39** | **37.7** | **0.015** | **2 %** | |
| Lumina-Image 2.0, 4K | plain CFG, w = 4 | 100 | 13.9 | −1.28 | 23.0 | 0.150 | 0 % | +16.1 [14.8, 17.5] |
| | plain CFG, w = 16 | 100 | 26.6 | 0.56 | 35.0 | 0.038 | 8 % | +3.4 [2.8, 4.1] |
| | **REG, w = 4** | 100 | **30.1** | **1.32** | **37.4** | **0.023** | **4 %** | |
| Lumina-Image 2.0, 5K | plain CFG, w = 4 | 100 | 8.2 | −2.14 | 13.0 | 0.244 | 0 % | +21.6 [20.6, 22.5] |
| | plain CFG, w = 16 | 100 | 21.8 | −0.20 | 31.7 | 0.099 | 8 % | +7.9 [6.9, 9.0] |
| | **REG, w = 4** | 100 | **29.7** | **1.28** | **37.4** | **0.038** | **0 %** | |
| Lumina-Image 2.0, 6K ¹ | plain CFG, w = 16 | 100 | 14.2 | −1.41 | 22.9 | 0.168 | 0 % | +15.2 [13.9, 16.5] |
| | **REG, w = 4** | 100 | **29.4** | **1.30** | **37.5** | **0.062** | **4 %** | |
| Qwen-Image, 3K | plain CFG, w = 4 | 50 | 24.7 | 0.68 | 35.5 | 0.044 | 16 % | +4.5 [3.5, 5.6] |
| | plain CFG, w = 16 | 50 | 26.7 | 0.75 | 35.9 | 0.017 | 24 % | +2.5 [1.6, 3.5] |
| | **REG, w = 4** | 50 | **29.2** | **1.27** | **36.6** | **0.014** | **4 %** | |
| Qwen-Image, 4K ² | plain CFG, w = 4 | 50 | 24.7 | 0.53 | 35.2 | 0.068 | 8 % | +4.2 [2.9, 5.5] |
| | plain CFG, w = 16 | 50 | 28.3 | 1.03 | 36.2 | 0.019 | 4 % | +0.7 [−0.0, 1.4] |
| | **REG, w = 4** | 50 | **29.0** | **1.28** | **36.6** | 0.021 | **0 %** | |

¹ At 6K (52 minutes per image) plain CFG was run at the re-tuned weight only. A 0 % duplication rate in a collapsed row (plain w = 4 at 4K and 5K, plain w = 16 at 6K) means the subject is usually missing, not that the row is good.

² With Qwen's timestep shift capped at its 3K value for every method. Under the stock schedule the margin is +1.7 [0.8, 2.5]; part of that was REG tolerating a poor schedule better than the baseline, so the capped comparison is the fair one. **On this cell the HPSv2 interval includes zero**: REG matches the re-tuned baseline without tuning but does not beat it on that metric. It leads on ImageReward (+0.25 [0.09, 0.41]).

What the table supports:

- At the native weight, REG is far ahead of plain CFG on both models (+4.2 to +21.5 HPSv2).
- Against a baseline re-tuned per resolution, REG is ahead on five of six cells and level on the sixth. On Lumina the margin grows with the extrapolation ratio, and REG is higher on 76 %, 92 % and 100 % of prompts at 3K, 4K and 5K.
- The headline chart at the top of the page is drawn from the weight-sweep files, where the 4K and 5K points are on the first 50 prompts (30.4 and 30.0); the table above is on 100 (30.1 and 29.7).

<img src="assets/qwen_3k.jpg" alt="Qwen-Image at 3K on three prompts, three columns each: plain CFG at weight 4 is washed out or off-centre, plain CFG at weight 16 is over-contrasted, REG at weight 4 keeps the look of the native model." width="640">

*Qwen-Image at 3K. Columns: plain CFG w = 4, plain CFG w = 16, REG w = 4. Selection rule: the three prompts whose REG-versus-re-tuned HPSv2 gap is closest to the median of the 50 (gaps +2.16, +2.20, +2.24; median +2.18).*

### Ablation

Lumina-Image 2.0 at 4K, 100 prompts.

| Configuration | HPSv2 | ImageReward | CLIP | patch-CLIP | patch-KID ↓ |
|---|---|---|---|---|---|
| plain CFG, w = 4 | 13.9 | −1.28 | 23.0 | 13.3 | 0.150 |
| plain CFG, w = 16 | 26.6 | 0.56 | 35.0 | 21.1 | 0.038 |
| single anchor (Upsample Guidance form) | 28.9 | 1.37 | 37.4 | 20.4 | 0.043 |
| + pyramid | 30.0 | 1.35 | 37.5 | 23.6 | 0.027 |
| + super-native weight | 29.7 | 1.34 | 37.2 | 22.6 | 0.027 |
| + both (**REG**) | **30.1** | 1.32 | 37.4 | **23.8** | **0.023** |

- The pyramid carries the preference gain over the single anchor: +1.02 HPSv2 [0.74, 1.32], higher on 75 % of prompts.
- The super-native term improves the patch statistics. Its effect on HPSv2 on top of the pyramid is not significant (+0.11 [−0.05, 0.28]), and ImageReward moves slightly the other way (−0.03 [−0.06, −0.01]). It is kept for the texture statistic, not for the preference score.

### Prompt adherence: GenEval and DrawBench

<img src="assets/geneval_pairs.jpg" alt="Six GenEval prompts, one per task. For each: the native 1K image, the 4K image with plain CFG at weight 16, and the 4K image with REG. Plain CFG loses the object to texture in four of the six; REG keeps the objects." width="800">

*GenEval, one prompt per task. Selection rule: the lowest-index prompt for which the official evaluator passes the native 1K image, fails plain CFG at 4K (w = 16) and passes REG at 4K.*

GenEval on Lumina-Image 2.0 (553 prompts, the official detector-based evaluator, one image per prompt, same seeds):

| Task | n | 1K native, w = 4 | 4K plain, w = 16 | **4K REG, w = 4** | REG − plain at 4K [95 % CI] |
|---|---|---|---|---|---|
| Single object | 80 | 1.00 | 0.49 | **0.96** | +0.48 [0.36, 0.59] |
| Two objects | 99 | 0.90 | 0.20 | **0.85** | +0.65 [0.55, 0.75] |
| Counting | 80 | 0.65 | 0.19 | **0.55** | +0.36 [0.23, 0.50] |
| Colours | 94 | 0.86 | 0.33 | **0.84** | +0.51 [0.40, 0.62] |
| Position | 100 | 0.32 | 0.09 | **0.31** | +0.22 [0.12, 0.32] |
| Colour attribution | 100 | 0.58 | 0.16 | **0.56** | +0.40 [0.29, 0.50] |
| **Overall** | 553 | 0.72 | 0.24 | **0.68** | +0.44 [0.39, 0.48] |

The native 1K score reproduces the published one (0.72 against 0.73). REG at 4K is −0.04 [−0.08, −0.00] from native; plain CFG at its best weight is −0.48. 258 prompts are right only under REG and 17 only under plain CFG.

<details>
<summary><b>DrawBench per category</b> (200 prompts, HPSv2)</summary>

| Category | n | Lumina 4K, plain w = 4 | Lumina 4K, plain w = 16 | **Lumina 4K, REG** | Qwen 3K, plain w = 16 | **Qwen 3K, REG** |
|---|---|---|---|---|---|---|
| Colors | 25 | 11.4 | 21.7 | **28.7** | 25.9 | **30.9** |
| Conflicting | 10 | 9.5 | 22.2 | **30.1** | 26.9 | **33.8** |
| Counting | 19 | 8.0 | 24.1 | **29.8** | 25.6 | **32.2** |
| DALL-E | 20 | 10.9 | 22.3 | **27.1** | 23.5 | **28.1** |
| Descriptions | 20 | 8.9 | 16.3 | **23.2** | 19.4 | **25.0** |
| Gary Marcus et al. | 10 | 7.7 | 22.2 | **27.9** | 25.8 | **31.0** |
| Misspellings | 10 | 10.7 | 10.6 | **19.3** | 17.4 | **21.8** |
| Positional | 20 | 9.3 | 22.8 | **28.7** | 26.2 | **31.9** |
| Rare Words | 7 | 13.6 | 13.4 | **15.5** | 15.2 | **22.3** |
| Reddit | 38 | 9.8 | 21.7 | **29.9** | 27.3 | **31.7** |
| Text | 21 | 7.4 | 19.3 | **26.0** | 24.2 | **30.4** |
| **All** | 200 | 9.6 | 20.5 | **27.1** | 24.3 | **29.8** |

</details>

On DrawBench, REG leads the best plain weight by +6.6 HPSv2 [5.8, 7.4] on Lumina-Image 2.0 at 4K and by +5.4 [4.9, 6.0] on Qwen-Image at 3K, and is ahead in all 11 categories on both.

### Other guidance methods at 4K

Lumina-Image 2.0, 100 prompts, same prompts and seeds as the main table. Each method uses its published or 1K-calibrated settings; none was searched over at 4K.

| Method | HPSv2 | patch-KID ↓ | Detail | s / image | REG − row, HPSv2 [95 % CI] |
|---|---|---|---|---|---|
| Adaptive Projected Guidance, projection only, w = 16 | 23.5 | 0.059 | 32.5 | 697 | +6.5 [5.7, 7.4] |
| Adaptive Projected Guidance, full recipe, w = 16 | 20.7 | 0.108 | 33.8 | 700 | +9.4 [8.3, 10.5] |
| plain CFG w = 4 + Token Perturbation Guidance | 16.3 | 0.123 | 21.9 | 1030 | +13.8 [12.3, 15.3] |
| plain CFG w = 16 + Token Perturbation Guidance | 26.9 | 0.033 | 38.3 | 1035 | +3.1 [2.6, 3.8] |
| plain CFG, w = 16 | 26.6 | 0.038 | 37.2 | 697 | +3.4 [2.8, 4.1] |
| **REG, w = 4** | 30.1 | 0.023 | 41.7 | 796 | |
| REG + Token Perturbation Guidance | 30.3 | 0.021 | 45.1 | 1142 | −0.2 [−0.3, −0.1] |

- Methods designed to improve guidance at the training resolution do not repair the native setting at 4K. Token Perturbation Guidance (NeurIPS 2025) lifts plain CFG at w = 4 from 13.9 to 16.3; Adaptive Projected Guidance (ICLR 2025) at w = 16 is below plain CFG at the same weight.
- This fits the diagnosis: these methods reshape the guidance update, and the deficit is in the base prediction.
- Once the base prediction is anchored, perturbation guidance composes with REG: +0.2 HPSv2 for 44 % more time.

### Where REG does not win: cascades and upscaling

A different family samples a 1K image first, upsamples it, adds noise back and finishes the trajectory at the target size. We ran three members at 4K on the same 100 prompts: **hires fix** (the common practical pipeline), **HiFlow** (NeurIPS 2025; our port of the official FLUX code to Lumina-Image 2.0), and hires fix with REG as the guidance of its 4K stage.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/preference_vs_detail_dark.svg">
  <img src="assets/preference_vs_detail_light.svg" alt="Scatter plot of HPSv2 against native-scale detail at 4K. Hires fix, HiFlow and hires fix plus REG sit at 30 to 31 HPSv2 with detail between 5 and 16. REG and REG plus TPG sit at 30 HPSv2 with detail 42 to 45. Plain CFG at weight 16 and APG are lower on HPSv2 with detail 33 to 37." width="800">
</picture>

| Method | HPSv2 | ImageReward | CLIP | patch-KID ↓ | Detail | s / image | REG − row, HPSv2 [95 % CI] |
|---|---|---|---|---|---|---|---|
| Hires fix, strength 0.35, w = 4 | 30.8 | 1.48 | 37.6 | 0.033 | 3.6 | 253 | −0.8 [−1.1, −0.4] |
| Hires fix, strength 0.35, 4K stage re-tuned to w = 16 | **31.2** | 1.46 | 37.8 | 0.027 | 4.6 | 257 | −1.1 [−1.5, −0.8] |
| Hires fix, strength 0.60, w = 4 | 28.4 | 1.31 | 36.8 | 0.046 | 3.6 | 441 | +1.7 [1.2, 2.1] |
| HiFlow (our port), w = 4 at every stage | 30.4 | 1.46 | 37.5 | 0.033 | 15.1 | 303 | −0.3 [−0.7, 0.0] |
| HiFlow (our port), official stage ratios | 30.7 | 1.46 | 37.5 | 0.031 | 16.0 | 303 | −0.6 [−1.0, −0.2] |
| Hires fix + REG in the 4K stage, last 35 % of steps | 30.9 | 1.44 | 37.4 | 0.028 | 4.9 | 288 | −0.9 [−1.2, −0.5] |
| Hires fix + REG in the 4K stage, last 60 % | 30.6 | 1.44 | 37.5 | 0.026 | 6.4 | 500 | −0.5 [−0.9, −0.2] |
| Hires fix + REG in the 4K stage, last 80 % | 30.1 | 1.40 | 37.3 | 0.025 | 9.1 | 663 | −0.1 [−0.4, 0.3] |
| **REG, w = 4** (from pure noise) | 30.1 | 1.32 | 37.4 | **0.023** | **41.7** | 796 | |

A negative last column means the row scores higher than REG.

<img src="assets/cascade_crops_4k.jpg" alt="The lake prompt at 4K from hires fix with a re-tuned second stage, HiFlow, and REG. Top row: full images. Bottom row: the same 440-pixel window at 1:1. Hires fix is smooth with no fine texture, HiFlow shows a faint woven texture, and REG is the sharpest with visible pixel-scale blockiness." width="800">

*The lake prompt (seed 24) at 4K. Top: full image downscaled. Bottom: a fixed 440 × 440 window at 1:1. Layouts differ between methods, so the window does not show identical content. Built by [scripts/readme_crops.py](scripts/readme_crops.py).*

What these results say, and what they do not:

- **On the downscaled preference scorers, the cascades are at or above REG.** Hires fix with a re-tuned second stage is the highest-scoring 4K method we ran. REG has the lowest patch-KID and by far the most native-scale detail.
- **The scorers cannot see the difference that matters.** HPSv2 and ImageReward rate a 1024-px downscale, on which a 4K image made from a 1K image *is* the 1K image. A 1K image upscaled four times with Lanczos scores 32.3 HPSv2, above every 4K method here, with a detail statistic of 4.2 (50 prompts).
- **More detail is not automatically better detail.** REG's 1:1 crops show pixel-scale blockiness and speckle (visible above), which the detail statistic counts as detail. HiFlow's crops show a faint woven texture. Neither artefact is penalised by the downscaled scorers.
- **REG does not add detail to a cascade.** With REG as the guidance of the 4K stage, detail stays at 5 to 9 even when that stage runs 80 % of the steps, and every metric moves smoothly toward plain REG as the stage gets longer. Starting from an upscaled image suppresses fine detail regardless of the guidance. We have not tested why.
- **A human study at full resolution is the missing measurement.** The pipeline for it is built ([study/](study/): blind pairs, synchronised 1:1 viewer, bootstrap analysis over raters and prompts) and has not been run.
- **The HiFlow rows measure our port, not the released system.** Three FLUX-specific stabilisers of the official script (a shifted patch grid, a fixed position-encoding factor, proportional attention) were not ported.

<details>
<summary><b>Generate at 1K and upscale</b> (50 prompts, with the scorers also run on full-resolution crops)</summary>

| 4K output | HPSv2, downscaled | ImageReward, downscaled | HPSv2, native crops | ImageReward, native crops | patch-CLIP | patch-KID ↓ | Detail | s / image |
|---|---|---|---|---|---|---|---|---|
| 1K plain CFG, Lanczos 4× | 32.3 | 1.49 | 15.0 | −1.50 | 24.2 | 0.036 | 4.2 | 18 |
| 1K plain CFG, Real-ESRGAN 4× | 31.8 | 1.47 | 14.6 | −1.71 | 24.5 | 0.026 | 16.5 | 22 |
| 4K plain CFG, w = 4 | 14.3 | −1.27 | 9.2 | −2.16 | 13.1 | 0.151 | 19.0 | 697 |
| 4K plain CFG, w = 16 | 27.2 | 0.59 | 13.7 | −1.87 | 21.1 | 0.037 | 38.3 | 697 |
| **4K REG, w = 4** | 30.4 | 1.31 | 14.6 | −1.74 | 23.6 | 0.023 | 41.1 | 796 |

"Native crops" runs the same scorers on four 1024-px quadrant crops at full resolution. Those scorers were trained on whole images, so their absolute values on crops are low for every method and should be read only as a ranking.

<img src="assets/upscale_crops_4k.jpg" alt="The same 440-pixel region at 1:1 of a 4K output for the lake prompt: 1K image upscaled by Lanczos, upscaled by Real-ESRGAN, plain CFG at weight 16, and REG." width="800">

*The same 440-px region at 1:1 (lake prompt, seed 24): Lanczos upscale, Real-ESRGAN upscale, plain CFG w = 16, REG.*

</details>

### Robustness

**Second seed.** The four main 4K methods were re-run on the same 100 prompts with a different seed for every prompt.

| 4K, 100 prompts | HPSv2, seed 1 | HPSv2, seed 2 | REG − row, seed 1 | REG − row, seed 2 | Detail, seed 1 / seed 2 |
|---|---|---|---|---|---|
| REG, w = 4 | 30.1 | 30.1 | | | 41.7 / 42.4 |
| plain CFG, w = 16 | 26.6 | 26.5 | +3.4 [2.8, 4.1] | +3.6 [2.8, 4.5] | 37.2 / 39.7 |
| Hires fix, w = 4 | 30.8 | 30.8 | −0.8 [−1.1, −0.4] | −0.7 [−1.1, −0.3] | 3.6 / 3.6 |
| HiFlow, official ratios | 30.7 | 30.6 | −0.6 [−1.0, −0.2] | −0.6 [−0.9, −0.2] | 16.0 / 16.3 |

Every difference reproduces within its interval, in both directions: REG's lead over plain CFG and the cascades' lead over REG.

**Position-encoding branch.** Under dynamic YaRN instead of dynamic NTK, REG at 4K scores the same (30.2 against 30.1 HPSv2, 100 prompts). Its margin over the re-tuned weight is larger there, +4.8 [4.2, 5.4], and the re-tuned weight duplicates the subject in 68 % of single-subject images against 12 % for REG.

**Second model.** Qwen-Image is a different architecture at eight times the parameter count. The 3K result transfers (+2.5 [1.6, 3.5]); the 4K result is a tie on HPSv2, as reported in the main table.

### Cost

One RTX 5000 Ada (32 GB), 30 steps, Lumina-Image 2.0.

| | 3K | 4K | 5K | 6K |
|---|---|---|---|---|
| plain CFG, s / image | 287 | 697 | 1466 | not run |
| single anchor, s / image | 295 | 696 | not run | not run |
| REG, s / image | 343 | 794 | 1626 | 3142 |
| peak memory | 14.1 GB | 17.4 GB | 21.5 GB | 26.7 GB |

The anchor pass costs 1/*r*² of a full pass, so the single anchor is free at 4K; the pyramid level at half the output size accounts for REG's extra time. Peak memory is set by the full-resolution pass and is the same for every method.

## Uncurated samples and failure cases

<img src="assets/gallery_uncurated_4k.jpg" alt="Eight 4K prompts, three images each: plain CFG at weight 4, plain CFG at weight 16, REG at weight 4." width="800">

*Uncurated 4K samples on Lumina-Image 2.0. Selection rule: the first eight evaluation prompts in id order (a4k000 to a4k007), same seed within each block. In each block: plain CFG w = 4, plain CFG w = 16, REG w = 4.*

<img src="assets/crops_6k.jpg" alt="Four 512-pixel crops at 1:1 from 6K images: plain CFG at weight 16 and REG on a portrait prompt, and the same pair on a night-street prompt. Plain CFG has lost the subject in both; REG keeps it with a fine speckle." width="800">

*512-px crops at 1:1 from 6K images. Left pair: plain CFG w = 16 and REG on the portrait prompt; right pair: the same on the night-street prompt. Plain CFG has lost the subject in both. REG keeps it, with a residual pixel-scale speckle.*

<img src="assets/failures.jpg" alt="Left: three GenEval prompts (a parking meter, a baseball bat, a hair drier) that the model gets right at 1K and REG gets wrong at 4K. Right: a 1:1 crop of a 6K REG image showing fine speckle." width="800">

*Failure cases. Left, by rule: the three lowest-index GenEval prompts that Lumina-Image 2.0 gets right at 1K and REG gets wrong at 4K (a parking meter, a baseball bat, a hair drier; the detector finds no such object). Right: 1:1 crop of a 6K REG image with the residual speckle.*

## Evaluation protocol

**Prompts and seeds.** 200 prompts for the 1K and 2K sweeps and 100 at 3K to 6K: captions from the Aesthetic-4K evaluation set and single-subject prompts ("One zebra, on a roof") used to count missing and duplicated subjects. One image per prompt, with a fixed seed per prompt shared by every method in a comparison. GenEval (553 prompts) and DrawBench (200 prompts) use their published prompt lists.

**Metrics.**

| Metric | What it measures | Computed on |
|---|---|---|
| HPSv2.1 ([arXiv:2306.09341](https://arxiv.org/abs/2306.09341)) | Learned predictor of human preference given the prompt | 1024-px downscale |
| ImageReward (NeurIPS 2023) | A second learned preference predictor | 1024-px downscale |
| CLIP score | Image-text alignment | 1024-px downscale |
| patch-CLIP | Image-text alignment of local content | 1024-px patches at full resolution |
| patch-KID | Distance of texture statistics from real photographs | 1024-px patches at full resolution, against the 2K Aesthetic-4K reference images |
| Duplicated subject | Share of single-subject images with more than one instance | OWL-ViT detector |
| Detail | Standard deviation of the Laplacian over a centre crop | Full resolution |
| GenEval | Share of prompts whose objects, counts, colours and positions are detected | Official evaluator |

**Statistics.** Differences between methods are *paired*: for each prompt, the score of one method minus the score of the other on the same prompt and seed. Intervals are 95 % percentile bootstrap intervals over prompts ([scripts/reg_paired.py](scripts/reg_paired.py)). "Higher on x % of prompts" is the share of prompts with a positive paired difference. No correction for multiple comparisons is applied; the tables report every comparison that was run, including the ones REG loses.

**Baselines.** "Plain CFG, best weight" is selected by HPSv2 on the evaluation prompts themselves, from a sweep over weights and guidance intervals (11,800 images from 1K to 4K). This favours the baseline: its weight is tuned on the test set, and REG's is not tuned at all.

**Figures.** Images chosen by a rule state the rule in the caption. The three-prompt gallery at the top and the 6K crops, which use two of its prompts, are hand-picked. The lake prompt of the crop comparisons was chosen earlier as the prompt whose REG-versus-plain gap is the median of the first 50.

## Limitations

- **Preference scorers are blind above 1K.** The main metrics rate a downscale. They are valid for layout, subject and prompt adherence, which is where plain guidance fails, and they cannot rank methods that differ only in native-scale detail. No human study has been run yet.
- **Cascades score higher at 4K.** Stated above: hires fix and our HiFlow port lead REG by 0.6 to 1.1 HPSv2. The claim this project supports is about guidance (the native weight fails above the training resolution and REG restores it without re-tuning), not that REG is the best 4K pipeline.
- **Residual speckle.** REG images at 5K and 6K carry a pixel-scale speckle visible at 1:1, and patch-KID rises with size (0.015 at 3K to 0.062 at 6K).
- **Two models.** Both use real classifier-free guidance. FLUX.1-dev, whose guidance is distilled into the model, has a loader and a DyPE reproduction here but no REG results. On Qwen-Image at 4K, REG ties the re-tuned baseline.
- **Sample sizes.** 100 prompts per cell on Lumina (50 for plain w = 4 at 5K, the upscale comparison and Qwen-Image), one or two seeds. These sizes support the paired differences reported; they do not support per-category or per-style conclusions.
- **Baselines not run.** FreCaS, ResMaster and SEGA are not compared. Published methods were run with default settings transferred to a new model, not re-tuned.
- **One fixed constant.** The super-native factor of 3 was set during development on Lumina-Image 2.0 (pilots at 3K and 4K) and reused unchanged at every size and on Qwen-Image.

## Repository

About 7,700 lines of Python in 100 files, 47 unit tests, 77 job files (21,283 image specifications) and 228 result tables.

- **Samplers verified against the reference pipelines.** Lumina-Image 2.0 and Qwen-Image run through this project's own denoising loop, checked to be bit-identical to the stock `diffusers` pipelines. Reaching that for Qwen-Image meant finding two numerical discrepancies: the order of a timestep cast, and an all-ones attention mask that selects a different attention kernel.
- **One guidance abstraction.** CFG, CFG intervals, frequency-decoupled guidance, PAG, SEG, TPG, APG and the REG anchor are composable terms on one `Guidance` class ([reg/guidance/](reg/guidance/)).
- **Baselines implemented here.** DyPE reimplemented from the paper and the authors' code, reproduced on FLUX, then ported to Lumina and Qwen ([reg/extrap/dype.py](reg/extrap/dype.py)); hires fix and a HiFlow port in [reg/models/lumina.py](reg/models/lumina.py).
- **Memory work for 32 GB cards.** FP8 weight-only quantization for FLUX.1-dev and Qwen-Image, two-phase loading with a text-embedding cache, and tiled VAE decoding ([reg/models/](reg/models/)).
- **Evaluation stack.** CLIP score, patch FID/KID, HPSv2, ImageReward, an OWL-ViT subject counter and a speckle statistic, with paired bootstrap intervals ([reg/eval/](reg/eval/), [scripts/run_eval.py](scripts/run_eval.py), [scripts/run_pref.py](scripts/run_pref.py), [scripts/reg_paired.py](scripts/reg_paired.py)).
- **Human-study pipeline.** Blind pair builder, balanced rater assignment, a rating server with a synchronised 1:1 viewer, and the analysis ([study/](study/)).
- **Distributed job runner.** JSONL job files split across single-GPU servers, safe to resume, with a free-memory guard for shared machines ([scripts/run_grid.py](scripts/run_grid.py), [SERVER_SETUP.md](SERVER_SETUP.md)).

**How the research was run.** The project follows a written plan with go/no-go gates ([PLAN.md](PLAN.md)). Each hypothesis was recorded together with the experiment that would test it, and the ones that failed are kept in the record:

- Matching the size of the guidance signal per frequency band, the original hypothesis, was refuted by direct measurement.
- Anchoring only the guidance difference, not the base prediction, fails at 4K.
- Switching guidance off above the training-resolution limit makes images worse; the correct sign is more guidance there.
- Perturbation guidance does not repair the native setting at high resolution.
- REG in the second stage of a cascade does not restore native-scale detail.
- On Qwen-Image at 4K, REG matches the re-tuned baseline but does not beat it once both use the same schedule.

The day-by-day log is in [STATUS.md](STATUS.md).

| Path | Contents |
|---|---|
| [reg/](reg/) | Python package: `models/`, `guidance/`, `extrap/`, `eval/`, `diag/` |
| [scripts/](scripts/) | Sampling, the grid runner, scoring, figures, cluster utilities |
| [jobs/](jobs/) | Every experiment as a JSONL job file, one image per row |
| [results/](results/) | Scored results as CSV (generated images are kept off git) |
| [study/](study/) | Human-study pipeline |
| [tests/](tests/) | Unit tests; the GPU tests skip without CUDA |
| [03](03-literature-review.md), [04](04-novelty-check.md) | Literature review and novelty check |
| [05](05-method-and-contributions.md) | Method and contributions, with every revision dated |
| [06](06-compute-and-datasets.md), [07](07-dype-reference.md), [08](08-phase1-pilot.md) | Compute and datasets, the DyPE reference, the pilot experiments |

**Where each table comes from.**

| Result | Files in [results/](results/) |
|---|---|
| Main comparison | `lumina_{4k,5k,6k}_n100_*.csv`, `reg_weight_curve.csv` |
| Ablation | `lumina_4k_ablation_n100_*.csv`, `reg_paired_4k_ablation_n100_*.csv` |
| GenEval | `geneval_{1k,4k}_geneval.csv`, `geneval_4k_paired.csv`, `geneval_4k_vs_native_paired.csv` |
| Guidance methods at 4K | `lumina_4k_baselines_n100_*.csv`, `reg_4k_tpg_*.csv`, `reg_paired_4k_tpg_hps.csv` |
| Cascades | `reg_paired_4k_baselines2_*.csv`, `reg_paired_4k_hiflow_*.csv`, `reg_4k_hires_reg_*.csv`, `reg_paired_4k_hires_reg_*.csv` |
| Second seed | `reg_4k_seed2_*.csv`, `reg_paired_4k_seed2_*.csv` |
| YaRN branch | `lumina_4k_yarn_n100_*.csv`, `reg_paired_4k_yarn_n100_*.csv` |

## Running it

Requires Linux, Python 3.12 or later, and a CUDA GPU. Measured peak memory for Lumina-Image 2.0 is 12 GB at 1K, 17 GB at 4K and 27 GB at 6K; Qwen-Image needs 20 GB or more.

```bash
bash scripts/setup_env.sh                  # virtual environment from requirements.lock
export REG_DATA=/path/for/weights_and_outputs
source env.sh
python -m pytest tests                     # GPU tests skip without CUDA

# one image with plain CFG
python scripts/sample.py --prompt "a red fox in snow" --size 1024

# an experiment file on a single machine; REG rows carry an "anchor" entry
python scripts/run_grid.py --jobs jobs/reg_5k_grid.jsonl --out $REG_DATA/outputs/reg_5k_grid \
    --server-id 0 --num-servers 1

# score it: preference scorers, then alignment and patch statistics, then paired differences
python scripts/run_pref.py --out $REG_DATA/outputs/reg_5k_grid --group-by size method cfg --csv pref.csv
python scripts/run_eval.py --out $REG_DATA/outputs/reg_5k_grid --group-by size method cfg --skip ir fid --csv eval.csv
python scripts/reg_paired.py --metric hps --size 5120 --ref anchor_base_pyr_s12 --ref-cfg 4 \
    --dirs reg_5k_grid --csv paired.csv
```

A REG job row at 4K looks like this:

```json
{"model": "lumina", "prompt": "...", "height": 4096, "width": 4096, "extrap": "ntk", "guidance": 4.0,
 "anchor": {"scale": 4.0, "ratio": 4, "base": true, "levels": [2], "super_scale": 12.0}}
```

The two charts on this page are rebuilt from the committed CSVs by `python scripts/readme_figure.py` (standard library only).

## Author

Pourya Moghadam · [github.com/Pourya-Moghadam](https://github.com/Pourya-Moghadam)
