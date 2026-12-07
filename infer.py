"""Run DA-Edit on one image."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument(
        "--source",
        required=True,
        help="Source prompt with optional [phrase] annotations",
    )
    parser.add_argument(
        "--target",
        required=True,
        help="Target prompt with optional [phrase] annotations",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--model",
        default="black-forest-labs/FLUX.1-dev",
        help="Model ID or local Diffusers directory",
    )
    parser.add_argument("--seed", type=int, default=10)
    args = parser.parse_args()

    pipe = load_pipeline(args.model)
    edit_image(pipe, args.image, args.source, args.target, args.output, args.seed)


def load_pipeline(model):
    import torch
    from diffusers import FluxPipeline
    from da_edit.transformer_flux import FluxTransformer2DModel

    if not torch.cuda.is_available():
        raise RuntimeError("DA-Edit requires a CUDA device.")
    transformer = FluxTransformer2DModel.from_pretrained(
        model,
        subfolder="transformer",
        torch_dtype=torch.float16,
    )
    pipe = FluxPipeline.from_pretrained(
        model,
        transformer=transformer,
        torch_dtype=torch.float16,
    ).to("cuda:0")
    return pipe


def edit_image(pipe, image_path, source, target, output_path, seed):
    import torch
    from PIL import Image
    from da_edit.editing import edit_latent
    from da_edit.prompts import extract_prompt_phrase_annotations

    if image_path.resolve() == output_path.resolve():
        raise ValueError("Choose a separate output file to preserve the input.")
    with Image.open(image_path) as im:
        if im.width != im.height or im.width % 16:
            raise ValueError(
                "Use a square input with side length divisible by 16 (e.g. 1024)."
            )
        image = im.convert("RGB")
    src, src_phrases = extract_prompt_phrase_annotations(source)
    tar, tar_phrases = extract_prompt_phrase_annotations(target)
    if not src_phrases and not tar_phrases:
        src_phrases = tar_phrases = None

    vae = pipe.vae
    tensor = pipe.image_processor.preprocess(image).to(
        device=vae.device, dtype=vae.dtype
    )
    with torch.inference_mode(), torch.autocast("cuda"):
        latent = vae.encode(tensor).latent_dist.mode()
    latent = (latent - vae.config.shift_factor) * vae.config.scaling_factor
    torch.manual_seed(seed)
    edited = edit_latent(pipe, latent, src, tar, src_phrases, tar_phrases)
    edited = (edited / vae.config.scaling_factor + vae.config.shift_factor).to(tensor)
    with torch.inference_mode(), torch.autocast("cuda"):
        decoded = vae.decode(edited, return_dict=False)[0]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pipe.image_processor.postprocess(decoded)[0].save(output_path)
    print(output_path)


if __name__ == "__main__":
    main()
