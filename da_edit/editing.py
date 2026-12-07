"""DA-Edit inference on the FlowEdit sampling trajectory."""

from difflib import SequenceMatcher
import re
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion import (
    retrieve_timesteps,
)
from tqdm import tqdm
from . import transformer_flux as attention

_PROMPT_DIFF_STOPWORDS = {
    "a",
    "an",
    "the",
    "and",
    "or",
    "of",
    "to",
    "in",
    "on",
    "with",
    "by",
    "for",
    "from",
    "at",
    "as",
    "is",
    "are",
    "was",
    "were",
}


def _word_spans(text):
    return [
        (m.group(0), m.start(), m.end()) for m in re.finditer(r"[A-Za-z0-9']+", text)
    ]


def _infer_changed_phrases(src_prompt, tar_prompt, phrase_side):
    src_words = _word_spans(src_prompt)
    tar_words = _word_spans(tar_prompt)
    src_norm = [w.lower() for w, _, _ in src_words]
    tar_norm = [w.lower() for w, _, _ in tar_words]

    matcher = SequenceMatcher(None, src_norm, tar_norm, autojunk=False)
    phrases = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue

        if phrase_side == "source":
            if i1 == i2:
                continue
            phrase_words = src_words[i1:i2]
            prompt = src_prompt
        else:
            if j1 == j2:
                continue
            phrase_words = tar_words[j1:j2]
            prompt = tar_prompt

        while phrase_words and phrase_words[0][0].lower() in _PROMPT_DIFF_STOPWORDS:
            phrase_words = phrase_words[1:]
        while phrase_words and phrase_words[-1][0].lower() in _PROMPT_DIFF_STOPWORDS:
            phrase_words = phrase_words[:-1]
        if not phrase_words:
            continue

        start = phrase_words[0][1]
        end = phrase_words[-1][2]
        phrase = prompt[start:end].strip(" ,.;:!?\"'")
        if phrase and phrase.lower() not in [p.lower() for p in phrases]:
            phrases.append(phrase)

    return phrases


def infer_target_phrases(src_prompt, tar_prompt):
    return _infer_changed_phrases(src_prompt, tar_prompt, "target")


def infer_source_phrases(src_prompt, tar_prompt):
    return _infer_changed_phrases(src_prompt, tar_prompt, "source")


def _mark_phrase_by_offsets(mask, prompt, offsets, phrase):
    prompt_lower = prompt.lower()
    phrase_lower = phrase.lower()
    start = prompt_lower.find(phrase_lower)

    while start != -1:
        end = start + len(phrase_lower)
        for i, (tok_start, tok_end) in enumerate(offsets):
            if tok_start == tok_end:
                continue
            if tok_start < end and tok_end > start:
                mask[i] = 1.0
        start = prompt_lower.find(phrase_lower, end)


def _mark_phrase_by_token_ids(
    mask, tokenizer, prompt_input_ids, phrase, max_sequence_length
):
    phrase_variants = [phrase, " " + phrase]

    for phrase_text in phrase_variants:
        phrase_inputs = tokenizer(
            phrase_text,
            add_special_tokens=False,
            return_tensors=None,
        )
        phrase_ids = phrase_inputs["input_ids"]
        if phrase_ids and isinstance(phrase_ids[0], list):
            phrase_ids = phrase_ids[0]
        phrase_ids = [token_id for token_id in phrase_ids if token_id is not None]
        if not phrase_ids:
            continue

        input_ids = prompt_input_ids.tolist()
        phrase_len = len(phrase_ids)
        for i in range(0, min(len(input_ids), max_sequence_length) - phrase_len + 1):
            if input_ids[i : i + phrase_len] == phrase_ids:
                mask[i : i + phrase_len] = 1.0


def build_target_semantic_mask(
    pipe,
    src_prompt,
    tar_prompt,
    device,
    target_phrases=None,
    max_sequence_length=512,
):
    if target_phrases is None:
        target_phrases = infer_target_phrases(src_prompt, tar_prompt)
    if isinstance(target_phrases, str):
        target_phrases = [target_phrases]

    tokenizer = getattr(pipe, "tokenizer_2", None) or getattr(pipe, "tokenizer", None)
    semantic_mask = torch.zeros(max_sequence_length, dtype=torch.float32)
    if tokenizer is None or not target_phrases:
        return semantic_mask.unsqueeze(0).to(device), target_phrases or []

    try:
        text_inputs = tokenizer(
            tar_prompt,
            padding="max_length",
            max_length=max_sequence_length,
            truncation=True,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        offsets = text_inputs["offset_mapping"][0].tolist()
        for phrase in target_phrases:
            _mark_phrase_by_offsets(semantic_mask, tar_prompt, offsets, phrase)
    except Exception:
        text_inputs = tokenizer(
            tar_prompt,
            padding="max_length",
            max_length=max_sequence_length,
            truncation=True,
            return_tensors="pt",
        )
        input_ids = text_inputs["input_ids"][0]
        for phrase in target_phrases:
            _mark_phrase_by_token_ids(
                semantic_mask, tokenizer, input_ids, phrase, max_sequence_length
            )

    return semantic_mask.unsqueeze(0).to(device), target_phrases


def build_source_semantic_mask(
    pipe,
    src_prompt,
    tar_prompt,
    device,
    source_phrases=None,
    max_sequence_length=512,
):
    if source_phrases is None:
        source_phrases = infer_source_phrases(src_prompt, tar_prompt)
    if isinstance(source_phrases, str):
        source_phrases = [source_phrases]

    tokenizer = getattr(pipe, "tokenizer_2", None) or getattr(pipe, "tokenizer", None)
    semantic_mask = torch.zeros(max_sequence_length, dtype=torch.float32)
    if tokenizer is None or not source_phrases:
        return semantic_mask.unsqueeze(0).to(device), source_phrases or []

    try:
        text_inputs = tokenizer(
            src_prompt,
            padding="max_length",
            max_length=max_sequence_length,
            truncation=True,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        offsets = text_inputs["offset_mapping"][0].tolist()
        for phrase in source_phrases:
            _mark_phrase_by_offsets(semantic_mask, src_prompt, offsets, phrase)
    except Exception:
        text_inputs = tokenizer(
            src_prompt,
            padding="max_length",
            max_length=max_sequence_length,
            truncation=True,
            return_tensors="pt",
        )
        input_ids = text_inputs["input_ids"][0]
        for phrase in source_phrases:
            _mark_phrase_by_token_ids(
                semantic_mask, tokenizer, input_ids, phrase, max_sequence_length
            )

    return semantic_mask.unsqueeze(0).to(device), source_phrases


def _dilate_binary_mask(mask_2d, radius):
    if radius <= 0:
        return mask_2d

    kernel = 2 * radius + 1
    return F.max_pool2d(
        mask_2d,
        kernel_size=kernel,
        stride=1,
        padding=radius,
    ).clamp(0, 1)


def _remove_small_components(mask_2d, min_component_area=20):
    """
    mask_2d: torch.Tensor, shape [1, 1, H, W], values in {0, 1}
    Remove white connected components smaller than min_component_area.
    """
    mask_np = mask_2d.detach().float().cpu().numpy()[0, 0]
    binary = (mask_np > 0.5).astype(np.uint8)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )
    if num_labels <= 1:
        return mask_2d

    keep = np.zeros_like(binary, dtype=np.uint8)

    for label_idx in range(1, num_labels):
        area = stats[label_idx, cv2.CC_STAT_AREA]
        if area >= min_component_area:
            keep[labels == label_idx] = 1

    if keep.sum() == 0:
        keep = binary

    keep = torch.from_numpy(keep).to(device=mask_2d.device, dtype=mask_2d.dtype)
    return keep[None, None]


def _fill_internal_black_components(mask_2d, max_hole_area=80):
    """
    mask_2d: torch.Tensor, shape [1, 1, H, W], values in {0, 1}
    Fill black components that are enclosed by the white mask.
    """
    mask_np = mask_2d.detach().float().cpu().numpy()[0, 0]
    binary = (mask_np > 0.5).astype(np.uint8)

    inv = 1 - binary
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
    if num_labels <= 1:
        return mask_2d

    h, w = binary.shape
    filled = binary.copy()

    for label_idx in range(1, num_labels):
        x = stats[label_idx, cv2.CC_STAT_LEFT]
        y = stats[label_idx, cv2.CC_STAT_TOP]
        ww = stats[label_idx, cv2.CC_STAT_WIDTH]
        hh = stats[label_idx, cv2.CC_STAT_HEIGHT]
        area = stats[label_idx, cv2.CC_STAT_AREA]

        touches_border = x == 0 or y == 0 or x + ww >= w or y + hh >= h

        if (not touches_border) and area <= max_hole_area:
            filled[labels == label_idx] = 1

    filled = torch.from_numpy(filled).to(device=mask_2d.device, dtype=mask_2d.dtype)
    return filled[None, None]


def _postprocess_auto_mask_from_heatmap(
    heatmap,
    threshold=0.55,
    quantile=0.72,
    dilate=3,
    blur_kernel=7,
    norm_low_quantile=0.05,
    norm_high_quantile=0.99,
    min_component_ratio=0.003,
):
    if heatmap is None:
        return None, None

    if heatmap.dim() == 3:
        heatmap = heatmap.mean(dim=0)
    if heatmap.dim() == 2 and heatmap.shape[0] == 1:
        heatmap = heatmap[0]

    heatmap = heatmap.detach().float()

    heat_low = torch.quantile(heatmap, norm_low_quantile)
    heat_high = torch.quantile(heatmap, norm_high_quantile)
    heatmap = ((heatmap - heat_low) / (heat_high - heat_low + 1e-6)).clamp(0, 1)

    side = int(round(heatmap.numel() ** 0.5))
    if side * side != heatmap.numel():
        return None, heatmap

    heatmap_2d = heatmap.reshape(1, 1, side, side)

    q_value = torch.quantile(heatmap, quantile)
    cutoff = max(float(q_value.item()), threshold)
    mask = (heatmap_2d >= cutoff).float()

    connect_mask = _dilate_binary_mask(mask, radius=1)

    main_region = _remove_small_components(connect_mask, min_component_area=27)

    mask = mask * main_region

    if dilate > 0:
        mask = _dilate_binary_mask(mask, radius=dilate)

    mask = _fill_internal_black_components(mask, max_hole_area=80)

    if blur_kernel > 1:
        if blur_kernel % 2 == 0:
            blur_kernel += 1
        mask = F.avg_pool2d(
            mask, kernel_size=blur_kernel, stride=1, padding=blur_kernel // 2
        )

    mask = mask.clamp(0, 1)
    return mask.reshape(1, side * side, 1), heatmap_2d


def calculate_shift(
    image_seq_len,
    base_seq_len: int = 256,
    max_seq_len: int = 4096,
    base_shift: float = 0.5,
    max_shift: float = 1.16,
):
    m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
    b = base_shift - m * base_seq_len
    mu = image_seq_len * m + b
    return mu


def calc_v_flux(
    pipe,
    latents,
    prompt_embeds,
    pooled_prompt_embeds,
    guidance,
    text_ids,
    latent_image_ids,
    t,
    label=0,
    mask=None,
    semantic_mask=None,
    semantic_strength=0.0,
    source_suppress_scale=0.0,
    collect_source_heatmap=False,
    semantic_layer_start=8,
    semantic_layer_end=57,
):

    timestep = t.expand(latents.shape[0])

    with torch.no_grad():
        noise_pred = pipe.transformer(
            hidden_states=latents,
            timestep=timestep / 1000,
            guidance=guidance,
            encoder_hidden_states=prompt_embeds,
            txt_ids=text_ids,
            img_ids=latent_image_ids,
            pooled_projections=pooled_prompt_embeds,
            joint_attention_kwargs=None,
            return_dict=False,
            label=label,
            mask=mask,
            semantic_mask=semantic_mask,
            semantic_strength=semantic_strength,
            source_suppress_scale=source_suppress_scale,
            collect_source_heatmap=collect_source_heatmap,
            semantic_layer_start=semantic_layer_start,
            semantic_layer_end=semantic_layer_end,
        )[0]

    return noise_pred


@torch.no_grad()
def edit_latent(pipe, latent, source, target, source_phrases, target_phrases):
    """Edit one encoded image using the fixed 28-step inference configuration."""
    device = latent.device
    height, width = (v * pipe.vae_scale_factor for v in latent.shape[-2:])
    channels = pipe.transformer.config.in_channels // 4
    latent, image_ids = pipe.prepare_latents(
        batch_size=1,
        num_channels_latents=channels,
        height=height,
        width=width,
        dtype=latent.dtype,
        device=device,
        generator=None,
        latents=latent,
    )
    original = pipe._pack_latents(latent, 1, channels, *latent.shape[-2:])
    scheduler = pipe.scheduler
    config = scheduler.config
    shift = calculate_shift(
        original.shape[1],
        config.base_image_seq_len,
        config.max_image_seq_len,
        config.base_shift,
        config.max_shift,
    )
    timesteps, _ = retrieve_timesteps(
        scheduler,
        28,
        device,
        timesteps=None,
        sigmas=np.linspace(1.0, 1 / 28, 28),
        mu=shift,
    )
    source_embedding, source_pooled, source_ids = pipe.encode_prompt(
        prompt=source, prompt_2=None, device=device
    )
    target_embedding, target_pooled, target_ids = pipe.encode_prompt(
        prompt=target, prompt_2=None, device=device
    )
    src_mask, _ = build_source_semantic_mask(
        pipe, source, target, device, source_phrases, source_embedding.shape[1]
    )
    tar_mask, phrases = build_target_semantic_mask(
        pipe, source, target, device, target_phrases, target_embedding.shape[1]
    )
    if not src_mask.any():
        src_mask = None
    if phrases and not tar_mask.any():
        tar_mask = None

    def velocity(x, t, source_branch, **kwargs):
        embedding, pooled, ids, guidance = (
            (source_embedding, source_pooled, source_ids, 1.5)
            if source_branch
            else (target_embedding, target_pooled, target_ids, 5.5)
        )
        return calc_v_flux(
            pipe,
            x,
            embedding,
            pooled,
            torch.tensor([guidance], device=device),
            ids,
            image_ids,
            t,
            label=int(source_branch),
            semantic_mask=src_mask if source_branch else tar_mask,
            **kwargs,
        )

    attention.reset_flowedit_caches()
    try:
        mask = None
        if src_mask is not None:
            t = timesteps[-1]
            sigma = t / 1000
            noised = (1 - sigma) * original + sigma * torch.randn_like(original)
            velocity(
                noised, t, True, collect_source_heatmap=True, semantic_layer_start=0
            )
            mask, _ = _postprocess_auto_mask_from_heatmap(
                attention.get_source_semantic_heatmap(),
                threshold=0.6,
                quantile=0.7,
                dilate=4,
                blur_kernel=1,
            )
            attention.reset_flowedit_caches()
        if mask is None:
            mask = original.new_ones((1, original.shape[1], 1))
        mask = mask.to(device=device, dtype=original.dtype)
        edited = original.clone()
        for index, t in enumerate(tqdm(timesteps[4:], desc="Editing")):
            scheduler._init_step_index(t)
            sigma = scheduler.sigmas[scheduler.step_index]
            next_sigma = scheduler.sigmas[scheduler.step_index + 1]
            noisy_source = (1 - sigma) * original + sigma * torch.randn_like(original)
            noisy_target = (
                noisy_source.clone() if index == 0 else edited + noisy_source - original
            )
            src_velocity = velocity(noisy_source, t, True)
            tar_velocity = velocity(
                noisy_target,
                t,
                False,
                mask=mask,
                semantic_strength=0.25 * float(sigma),
                source_suppress_scale=0.75,
            )
            delta = tar_velocity - src_velocity
            edited = (edited.float() + (next_sigma - sigma) * delta).to(delta.dtype)
        return pipe._unpack_latents(edited, height, width, pipe.vae_scale_factor)
    finally:
        attention.reset_flowedit_caches()
