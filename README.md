# DifFRACT: Diffusion Feature Reconstruction and Attribution for Circuit Tracing

<a href="https://arxiv.org/pdf/2606.15796"><img src="https://img.shields.io/badge/Paper-PDF-b31b1b.svg" height=22.5></a>
<a href="https://artalmaz31.github.io/DifFRACT/"><img src="https://img.shields.io/badge/Project-Page-blue" height=22.5></a>
<a href="https://huggingface.co/Artalmaz31/DifFRACT"><img src="https://img.shields.io/badge/HuggingFace-Weights-yellow?logo=huggingface" height=22.5></a>
<a href="https://colab.research.google.com/github/Artalmaz31/DifFRACT/blob/main/walkthrough.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" height=22.5></a>
<a href="./LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-green" height=22.5></a>

<p align="center">
  <img src="assets/architecture.png" width="90%" alt="Timestep-conditioned transcoder architecture"/>
</p>

This is the code accompanying the paper *DifFRACT: Diffusion Feature Reconstruction and Attribution
for Circuit Tracing* ([arXiv:2606.15796](https://arxiv.org/abs/2606.15796)).
The [project page](https://artalmaz31.github.io/DifFRACT/) presents its case studies with their
attribution graphs, which can be explored in the browser.

This repository contains tools for understanding what happens inside multimodal diffusion transformers (MM-DiT)
such as [FLUX.1 [schnell]](https://huggingface.co/black-forest-labs/FLUX.1-schnell),
[FLUX.1 [dev]](https://huggingface.co/black-forest-labs/FLUX.1-dev) and
[Stable Diffusion 3.5 Medium](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium).
A transcoder decomposes an MLP sublayer into a sparse linear combination of interpretable features;
conditioning it on the denoising timestep lets a single transcoder track how a feature's behavior
changes across the diffusion trajectory. By substituting transcoders into a frozen
**Local Replacement Model**, we can extract fine-grained **attribution graphs** (the circuits of
features that produce a given behavior) and intervene on them.

<p align="center">
  <img src="assets/method.png" width="90%" alt="Attribution-graph construction: initialization, iterative expansion, compaction, aggregation"/>
</p>

## Quick start

1. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Authenticate to the Hugging Face Hub (FLUX.1-schnell is gated) and download the trained
   weights from [`Artalmaz31/DifFRACT`](https://huggingface.co/Artalmaz31/DifFRACT), then
   point `TRANSCODERS_DIR` at the directory holding the `transcoder_{stream}_{layer}.pt`
   checkpoints:

   ```bash
   hf auth login
   hf download Artalmaz31/DifFRACT --repo-type model --local-dir weights
   export TRANSCODERS_DIR=weights/flux-schnell-transcoders
   ```

   The release holds one folder of transcoders per backbone: `flux-schnell-transcoders/` (image
   and text streams for layers 0-15 and 18, used by the walkthrough and case studies),
   `flux-dev-transcoders/` and `sd3-5-medium-transcoders/` (both streams, layers 0-15), plus the
   6 SAE baselines in `flux-schnell-saes/` (layers 6/12/18) for the sparsity-faithfulness
   comparison.

   Use `hf download Artalmaz31/DifFRACT --include "flux-schnell-transcoders/*" --local-dir weights`
   to fetch a single folder.

3. Work through [`walkthrough.ipynb`](walkthrough.ipynb): it loads FLUX.1 [schnell], builds the Local
   Replacement Model, traces and prunes a circuit for one feature, renders the interactive
   attribution graph, and runs a circuit-guided intervention end to end.

To train the timestep-conditioned transcoders yourself, run:

```bash
python train_transcoder.py --layers $(seq 0 15) --save-dir ./output
```

Key flags: `--layers` (block indices, both `img` and `txt` streams trained per layer;
default `6 12 18`), `--save-dir` (checkpoint output dir), `--dataset-id` (HF prompt corpus, default
`yvdao/midjourney-v6`), `--l1-img` / `--l1-txt` (sparsity coefficients, default `3e-4` / `5e-5`),
`--cycles`, `--buffer-size`, `--batch-size`, `--device`. Checkpoints are written to
`{save-dir}/best/transcoder_{stream}_{layer}.pt` (best by validation cosine) and `{save-dir}/last/`;
point `TRANSCODERS_DIR` at `{save-dir}/best` to use them.

To resume an interrupted run, use:

```bash
python train_transcoder.py --layers $(seq 0 15) --save-dir ./output \
    --resume ./output/best --cycles-done 128
```

### Other backbones

`--model` selects the architecture:

| `--model` | Backbone | Residual width | Dual-stream blocks |
|---|---|---|---|
| `flux-schnell` *(default)* | FLUX.1-schnell | 3072 | 19 |
| `flux-dev` | FLUX.1-dev | 3072 | 19 |
| `sd3-medium` | Stable Diffusion 3 Medium | 1536 | 24 |
| `sd3.5-medium` | Stable Diffusion 3.5 Medium | 1536 | 24 |

```bash
python train_transcoder.py --model sd3-medium --layers 6 12 18 --save-dir ./output_sd3
```

Use `--model-id` to point at a local snapshot instead of the Hub (offline runners).

Circuit tracing takes the same four backbones. Use `LRMConfig.for_model`:

```python
from transcoder_circuits.replacement_model import LRMConfig
from transcoder_circuits.circuit_analysis import LRMPipeline

cfg = LRMConfig.for_model(
    "sd3-medium",
    transcoder_dir="output_sd3/best",
    target_layers=tuple(range(16)),
    cfg_branch="cond",
)
pipeline = LRMPipeline(cfg)
pipeline.initialize()
pipeline.load_transcoders()
```

### SAEs

To train the SAE baseline (identical architecture, but reconstructs the MLP output from itself
rather than from the MLP input, so its reconstruction error is comparable to a transcoder's), run:

```bash
python train_sae.py --layers 6 12 18 --save-dir ./output_sae
```

It takes the same flags and writes `{save-dir}/best/sae_{stream}_{layer}.pt`.

## Examples

Each notebook walks through experiments of the paper on a few examples; the rates reported in the
paper come from larger prompt grids labeled blind:

* [`case_study_color_prior.ipynb`](case_study_color_prior.ipynb): mitigating semantic color
  priors by suppressing only the image-stream color feature versus also suppressing associative
  text-stream sources read off its attribution graph, then a matched-budget comparison of those
  sources against activation-only selection: by activation, by contrast and by co-activation.
* [`case_study_concept_context.ipynb`](case_study_concept_context.ipynb): concept versus context
  steering, comparing features that fire on the concept tokens themselves against features that
  fire on semantically related context, at matched feature counts for a fair comparison.
* [`case_study_suppressor.ipynb`](case_study_suppressor.ipynb): suppressor features, a
  text-stream feature that suppresses a competing concept in the target's circuit.
* [`case_study_temporal.ipynb`](case_study_temporal.ipynb): the temporal evolution of an
  attribution graph, showing how the image- and text-stream attribution shares shift across the
  denoising steps of FLUX.1 [schnell], FLUX.1 [dev] and SD3.5 Medium (steps matched by noise
  level), with interactive per-step graphs and a causal stepwise-suppression check.

The exact feature sets of every case study are in
[`features.py`](features.py).

## Citation

If our work assists your research, feel free to give us a star and cite us using:

```bibtex
@misc{mazur2026diffractdiffusionfeaturereconstruction,
      title={DifFRACT: Diffusion Feature Reconstruction and Attribution for Circuit Tracing},
      author={Artyom Mazur and Nina Konovalova and Aibek Alanov},
      year={2026},
      eprint={2606.15796},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2606.15796},
}
```
