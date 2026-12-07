"""Generate DA-Edit results for a YAML list of edits."""

import argparse
from pathlib import Path

import yaml

from infer import edit_image, load_pipeline


def plan(manifest, root, output_dir):
    rows = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    jobs = []
    outputs = set()
    inputs = set()
    for row in rows:
        image = root / row["init_img"]
        if not image.is_file():
            raise FileNotFoundError(image)
        inputs.add(image.resolve())
        targets = row["target_prompts"]
        if not isinstance(targets, list) or not targets:
            raise ValueError(f"Expected a nonempty target_prompts list for {image}")
        for i, target in enumerate(targets):
            stem = image.stem if len(targets) == 1 else f"{image.stem}_{i}"
            output = output_dir / (stem + ".png")
            resolved_output = output.resolve()
            if resolved_output in outputs:
                raise ValueError(f"Duplicate output: {output}")
            outputs.add(resolved_output)
            jobs.append((image, row["source_prompt"], target, output, i))
    if inputs & outputs:
        raise ValueError("Choose an output directory separate from the input images.")
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default="black-forest-labs/FLUX.1-dev")
    parser.add_argument("--seed", type=int, default=10)
    args = parser.parse_args()
    jobs = plan(args.manifest, args.data_root, args.output_dir)
    pipe = load_pipeline(args.model)
    for image, source, target, output, target_index in jobs:
        edit_image(pipe, image, source, target, output, args.seed + target_index)


if __name__ == "__main__":
    main()
