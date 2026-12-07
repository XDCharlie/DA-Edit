# DA-Edit

Inference code for DA-Edit on FLUX.1-dev. Given an image, a source prompt, and a target prompt, DA-Edit produces an edited image. SSP uses the source phrase to locate the edit and selects source or target image Q/K/V features by region. CSE injects a residual computed from the selected target and source phrase contexts.ouwu

[![DA-Edit image editing examples](assets/figure1.png)](assets/figure1.pdf)

## Installation

Use Linux, Python 3.10–3.12 and a CUDA GPU. The reference setup uses one 48 GiB GPU, PyTorch 2.5.1 with CUDA 12.1, and Diffusers 0.36.0.

```bash
conda create -n da-edit python=3.10 -y
conda activate da-edit
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

Obtain FLUX.1-dev access through the [model repository](https://huggingface.co/black-forest-labs/FLUX.1-dev). For a Hub download, authenticate with `huggingface-cli login`. For offline inference, pass `--model /path/to/FLUX.1-dev` pointing to a Diffusers model directory containing `model_index.json` and its component subdirectories. The reference model revision is `3de623fc3c33e44ffbe2bad470d0f45bccf2eb21`.

## Edit an image

The included FlowEdit-Bench example edits a fluffy kitten into a puppy. For your own inputs, use a square RGB image with side length divisible by 16. The reference resolution is 1024 × 1024.

```bash
python infer.py --image examples/cat_1.png \
  --source 'A small [fluffy kitten] sitting in a grassy field. The [kitten] is positioned in the center of the scene, surrounded by a field. The [kitten] appears to be looking at something in the field.' \
  --target 'A small [puppy] sitting in a grassy field. The [puppy] is positioned in the center of the scene, surrounded by a field. The [puppy] appears to be looking at something in the field.' \
  --output results/cat_1.png
```

Brackets identify the phrases used by the editor. The code removes them before encoding the prompts. For additions, mark the supporting object in the source prompt and the new object in the target prompt. For removals, mark the object to remove in the source prompt and leave the target prompt unmarked. The removal branch uses the negative source context. When neither prompt contains brackets, the code estimates changed phrases from a word-level diff. The default seed is 10.

| Edit | Source prompt | Target prompt |
|---|---|---|
| Replace | A [brown dog] sitting on grass. | A [red fox] sitting on grass. |
| Add | A [dog] sitting on grass. | A dog wearing a [jeweled crown] sitting on grass. |
| Remove | A parked car with a [cat] on its hood. | A parked car. |

The implementation uses the final 24 steps of a 28-step schedule. The source and target guidance scales are 1.5 and 5.5. The default mask is computed once. Inference loads the repository's FLUX transformer directly.

## Batch inference on FlowEdit-Bench

The [release manifest](benchmarks/floweditbench/edits.yaml) contains all 281 annotated prompt pairs. Place the benchmark input images under `images_outputs/` inside your data directory. For example, with `--data-root /data/FlowEdit-Bench`, the first input is `/data/FlowEdit-Bench/images_outputs/bear_1.png`.

```bash
python batch_infer.py \
  --manifest benchmarks/floweditbench/edits.yaml \
  --data-root /data/FlowEdit-Bench \
  --output-dir results/floweditbench
```

Run the command from the repository root and replace `/data/FlowEdit-Bench` with your data directory. The script loads FLUX.1-dev once and writes one PNG per benchmark edit, e.g., `results/floweditbench/cat_1.png`. Use `--model /path/to/FLUX.1-dev` for local weights. Existing output files with matching names are overwritten.

## Implementation

- `infer.py` loads the model and handles image input and output.
- `da_edit/editing.py` implements the editing trajectory, phrase-token selection and mask construction.
- `da_edit/transformer_flux.py` implements CSE and SSP within FLUX attention.
- `da_edit/prompts.py` parses bracket annotations.

## Acknowledgments

The sampling implementation is adapted from [FlowEdit](https://github.com/fallenshock/FlowEdit). The FLUX transformer is adapted from [Diffusers](https://github.com/huggingface/diffusers/tree/v0.36.0). Upstream notices are included in `licenses/`. Model weights are distributed separately by Black Forest Labs.
