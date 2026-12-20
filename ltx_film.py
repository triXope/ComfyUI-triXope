"""LTX 2.5 helpers for Film Auteur Studio.

The module keeps the LTX-2.5 side of the studio separate from the existing
MiniMax-H3 engine. It builds LTX video/audio latents with ComfyUI's native
LTX nodes when they are installed, falls back to the same latent geometry,
samples the joint AV latent, and applies an LTX latent upscale checkpoint.

All ComfyUI/torch imports happen inside functions so importing this module in
a test or a partial ComfyUI install never needs the full runtime.
"""

from __future__ import annotations

import inspect
import os
import warnings

FAMILY_LTX = "ltx_2_5"
FAMILY_H3 = "minimax_h3"
FAMILY_UNKNOWN = "unknown"

_LTX_TOKENS = ("ltx", "lightricks", "ltxv", "ltxav")
_H3_TOKENS = ("minimax", "hailuo", "h3")


def model_family_from_name(name):
    """Guess the architecture from a checkpoint filename or path."""
    text = str(name or "").replace("\\", "/").lower()
    if any(token in text for token in _LTX_TOKENS):
        return FAMILY_LTX
    if any(token in text for token in _H3_TOKENS):
        return FAMILY_H3
    return FAMILY_UNKNOWN


def detect_loaded_model_family(model):
    """Inspect a loaded ModelPatcher/diffusion model without side effects."""
    if model is None:
        return FAMILY_UNKNOWN
    visited = set()
    queue = [model]
    hints = []
    while queue and len(hints) < 96:
        obj = queue.pop(0)
        if obj is None or id(obj) in visited:
            continue
        visited.add(id(obj))
        hints.append(f"{type(obj).__module__}.{type(obj).__name__}".lower())
        inst_dict = getattr(obj, "__dict__", None)
        if not isinstance(inst_dict, dict):
            continue
        for attr in ("model", "diffusion_model", "model_config", "unet_config",
                     "latent_format"):
            child = inst_dict.get(attr) if attr in inst_dict else None
            if child is None:
                continue
            if isinstance(child, dict):
                hints.append(" ".join(
                    f"{key}:{value}" for key, value in child.items()
                    if isinstance(value, (str, int))
                ))
            else:
                queue.append(child)
    joined = " ".join(hints).lower()
    if any(token in joined for token in _LTX_TOKENS):
        return FAMILY_LTX
    if any(token in joined for token in _H3_TOKENS):
        return FAMILY_H3
    return FAMILY_UNKNOWN


def resolve_model_family(model=None, name="", default=FAMILY_H3):
    """Loaded model first, then filename; fall back to H3 to keep old files safe."""
    detected = detect_loaded_model_family(model)
    if detected != FAMILY_UNKNOWN:
        return detected
    named = model_family_from_name(name)
    if named != FAMILY_UNKNOWN:
        return named
    return default


def latent_upscale_family(name, fallback=FAMILY_H3):
    """The latent-upscale checkpoint decides which resizer path runs."""
    named = model_family_from_name(name)
    if named != FAMILY_UNKNOWN:
        return named
    return fallback


def align_ltx_frames(raw_frames):
    """LTX video VAE uses 8n+1 pixel frames (1, 9, 17, ..., 121)."""
    raw_frames = int(raw_frames)
    if raw_frames <= 1:
        return 1
    return ((raw_frames - 1 + 4) // 8) * 8 + 1


def ltx_video_frames_for_latents(latent_frames):
    latent_frames = int(latent_frames)
    if latent_frames < 1:
        return 0
    return (latent_frames - 1) * 8 + 1


def ltx_latent_step_for_frame(total, frame):
    total = max(1, int(total))
    frame = max(0, int(frame))
    return max(0, min(total - 1, frame // 8))


def ltx_latent_step_range_for_frames(total, first, last):
    """The [step_from, step_to) LTX latent steps covering [first, last)."""
    total = max(1, int(total))
    first = max(0, int(first))
    last = max(first, int(last))
    step_from = ltx_latent_step_for_frame(total, first)
    step_to = min(total, ltx_latent_step_for_frame(total, max(first, last - 1)) + 1)
    return step_from, step_to


def ltx_latent_step_geometry(total, first, last):
    """Pixel frame window and latent steps for an LTX saved video latent."""
    total = max(1, int(total))
    step_from, step_to = ltx_latent_step_range_for_frames(total, first, last)
    if step_to <= step_from:
        return None
    return {
        "first": max(0, int(first)),
        "last": max(max(0, int(first)) + 1, int(last)),
        "step_from": step_from,
        "step_to": step_to,
        "base": step_from * 8,
    }


def split_av_samples(samples):
    """Return (video, audio) streams for a nested/list/tuple AV latent."""
    if samples is None:
        return None, None
    streams = None
    if getattr(samples, "is_nested", False):
        unbind = getattr(samples, "unbind", None)
        if callable(unbind):
            try:
                streams = unbind()
            except Exception:
                streams = None
        if streams is None:
            streams = getattr(samples, "tensors", None)
    elif isinstance(samples, (list, tuple)):
        streams = samples
    elif hasattr(samples, "tensors"):
        streams = samples.tensors
    if streams is None:
        return samples, None
    streams = list(streams)
    if not streams:
        return None, None
    return streams[0], (streams[1] if len(streams) > 1 else None)


def _get_node_class(candidates):
    try:
        import nodes as comfy_nodes
        mappings = getattr(comfy_nodes, "NODE_CLASS_MAPPINGS", {})
        for name in candidates:
            if name in mappings:
                return mappings[name]
    except Exception:
        pass
    module_names = (
        "comfy_extras.nodes_lt",
        "comfy_extras.nodes_lt_audio",
        "comfy_extras.nodes_ltxv",
        "comfy_extras.nodes_minimax_h3",
        "comfy_extras.nodes_audio",
    )
    for module_name in module_names:
        try:
            module = __import__(module_name, fromlist=["*"])
        except Exception:
            continue
        mappings = getattr(module, "NODE_CLASS_MAPPINGS", {})
        for name in candidates:
            if name in mappings:
                return mappings[name]
            cls = getattr(module, name, None)
            if inspect.isclass(cls):
                return cls
        for obj in vars(module).values():
            if inspect.isclass(obj) and hasattr(obj, "define_schema"):
                try:
                    schema = obj.define_schema()
                    if getattr(schema, "node_id", None) in candidates:
                        return obj
                except Exception:
                    pass
    return None


def _unwrap_node_output(result):
    if result is None:
        return ()
    if isinstance(result, (tuple, list)):
        return tuple(result)
    for attr in ("args", "result", "results", "outputs"):
        value = getattr(result, attr, None)
        if isinstance(value, (tuple, list)):
            return tuple(value)
    try:
        return tuple(result)
    except TypeError:
        return (result,)


def _call_comfy_node(cls, **kwargs):
    if hasattr(cls, "execute") and callable(cls.execute):
        signature = inspect.signature(cls.execute)
        accepts_kwargs = any(
            parameter.kind == inspect.Parameter.VAR_KEYWORD
            for parameter in signature.parameters.values()
        )
        filtered = (
            kwargs if accepts_kwargs
            else {key: value for key, value in kwargs.items()
                  if key in signature.parameters}
        )
        return _unwrap_node_output(cls.execute(**filtered))
    instance = cls()
    fn_name = getattr(cls, "FUNCTION", None)
    if fn_name and fn_name != "EXECUTE_NORMALIZED" and hasattr(instance, fn_name):
        fn = getattr(instance, fn_name)
        signature = inspect.signature(fn)
        accepts_kwargs = any(
            parameter.kind == inspect.Parameter.VAR_KEYWORD
            for parameter in signature.parameters.values()
        )
        filtered = (
            kwargs if accepts_kwargs
            else {key: value for key, value in kwargs.items()
                  if key in signature.parameters}
        )
        return _unwrap_node_output(fn(**filtered))
    raise RuntimeError(f"Unable to invoke ComfyUI node class {cls}")


def _conditioning_set_values(conditioning, values):
    try:
        import node_helpers
        return node_helpers.conditioning_set_values(conditioning, values)
    except Exception:
        output = []
        for item in conditioning or ():
            cond = item[0] if isinstance(item, (list, tuple)) else item
            metadata = (
                dict(item[1]) if isinstance(item, (list, tuple))
                and len(item) > 1 and isinstance(item[1], dict) else {}
            )
            metadata.update(values)
            output.append([cond, metadata])
        return output


def encode_ltx_text(clip, prompt, negative=False):
    """Encode a prompt with an LTX CLIP into ComfyUI conditioning."""
    if clip is None:
        raise RuntimeError(
            "[LTXFilm] an LTX CLIP is needed to encode the shot prompt"
        )
    text = str(prompt or "")
    tokens = clip.tokenize(text)
    cond = None
    metadata = {}
    try:
        encoded = clip.encode_from_tokens(
            tokens, return_pooled=True, return_dict=True,
        )
        if isinstance(encoded, dict):
            cond = encoded.get("cond", encoded.get("conditioning"))
            metadata = {
                key: value for key, value in encoded.items()
                if key not in ("cond", "conditioning")
            }
        elif isinstance(encoded, (list, tuple)) and encoded:
            first = encoded[0]
            if isinstance(first, (list, tuple)) and len(first) >= 2:
                cond, metadata = first[0], dict(first[1])
            else:
                cond = first
    except Exception:
        encoded = clip.encode_from_tokens_scheduled(tokens)
        if isinstance(encoded, (list, tuple)) and encoded:
            first = encoded[0]
            if isinstance(first, (list, tuple)) and len(first) >= 2:
                cond, metadata = first[0], dict(first[1])
            else:
                cond = first
    if cond is None:
        raise RuntimeError("[LTXFilm] the LTX CLIP returned no conditioning")
    metadata = dict(metadata) if isinstance(metadata, dict) else {}
    metadata.setdefault("start_percent", 0.0)
    metadata.setdefault("end_percent", 1.0)
    if negative:
        metadata["negative"] = True
    return [[cond, metadata]]


def _make_negative(positive, clip, negative_prompt=""):
    if not str(negative_prompt or "").strip():
        try:
            import torch
            cond = torch.zeros_like(positive[0][0])
            return [[cond, dict(positive[0][1])]]
        except Exception:
            return positive
    try:
        return encode_ltx_text(clip, negative_prompt, negative=True)
    except Exception as error:
        warnings.warn(
            f"[LTXFilm] negative prompt encode failed ({error}); using zeroed "
            "negative conditioning",
            RuntimeWarning,
        )
        try:
            import torch
            return [[torch.zeros_like(positive[0][0]), dict(positive[0][1])]]
        except Exception:
            return positive


def _pack_nested_av(torch_module, nested_module, video_latent, audio_latent):
    video_samples = video_latent["samples"]
    audio_samples = audio_latent["samples"]
    out = dict(video_latent)
    out["samples"] = nested_module.NestedTensor((video_samples, audio_samples))
    video_mask = video_latent.get("noise_mask")
    audio_mask = audio_latent.get("noise_mask")
    if video_mask is not None or audio_mask is not None:
        if video_mask is None:
            video_mask = torch_module.ones(
                (video_samples.shape[0], 1, *video_samples.shape[2:]),
                dtype=torch_module.float32, device=video_samples.device,
            )
        if audio_mask is None:
            audio_mask = torch_module.ones_like(
                audio_samples, dtype=torch_module.float32,
                device=audio_samples.device,
            )
        out["noise_mask"] = nested_module.NestedTensor((video_mask, audio_mask))
    return out


def _audio_vae_attr(audio_vae, name, default=None):
    for owner in (audio_vae, getattr(audio_vae, "first_stage_model", None)):
        if owner is None:
            continue
        value = getattr(owner, name, None)
        if value is not None:
            return value
    return default


def _encode_audio_latent(audio_vae, audio, torch_module, comfy_module):
    enc_cls = _get_node_class(["LTXVAudioVAEEncode"])
    if enc_cls is not None:
        try:
            (latent,) = _call_comfy_node(
                enc_cls, audio=audio, audio_vae=audio_vae,
            )
            return dict(latent)
        except Exception as error:
            warnings.warn(
                f"[LTXFilm] LTXVAudioVAEEncode failed: {error}", RuntimeWarning,
            )
    if audio_vae is None or audio is None:
        return None
    waveform = audio.get("waveform") if isinstance(audio, dict) else audio
    if waveform is None:
        return None
    candidates = [waveform]
    try:
        if getattr(waveform, "dim", lambda: 0)() == 3:
            candidates.append(waveform.movedim(1, -1))
    except Exception:
        pass
    for candidate in candidates:
        try:
            encoded = audio_vae.encode(candidate)
            if isinstance(encoded, dict):
                encoded = encoded.get("samples")
            if encoded is not None:
                return {"samples": encoded}
        except Exception:
            continue
    return None


def _empty_audio_latent(audio_vae, torch_module, comfy_module, aligned_frames,
                        fps, batch_size):
    empty_cls = _get_node_class(["LTXVEmptyLatentAudio", "EmptyLTXVLatentAudio"])
    if empty_cls is not None:
        try:
            (latent,) = _call_comfy_node(
                empty_cls,
                frames_number=int(aligned_frames),
                frame_rate=int(round(float(fps))),
                batch_size=int(batch_size),
                audio_vae=audio_vae,
            )
            return dict(latent)
        except Exception as error:
            warnings.warn(
                f"[LTXFilm] LTXVEmptyLatentAudio failed: {error}", RuntimeWarning,
            )
    num_fn = _audio_vae_attr(audio_vae, "num_of_latents_from_frames")
    if callable(num_fn):
        try:
            num_lat = int(num_fn(int(aligned_frames), int(round(float(fps)))))
            channels = int(_audio_vae_attr(audio_vae, "latent_channels", 8) or 8)
            frequency = int(
                _audio_vae_attr(audio_vae, "latent_frequency_bins", 16) or 16
            )
            device = _comfy_device(comfy_module)
            samples = torch_module.zeros(
                (int(batch_size), channels, max(1, num_lat), max(1, frequency)),
                dtype=torch_module.float32, device=device,
            )
            return {"samples": samples}
        except Exception as error:
            warnings.warn(
                f"[LTXFilm] LTX audio geometry fallback failed: {error}",
                RuntimeWarning,
            )
    device = _comfy_device(comfy_module)
    return {
        "samples": torch_module.zeros(
            (int(batch_size), 8, 1, 16), dtype=torch_module.float32, device=device,
        )
    }


def _comfy_device(comfy_module):
    try:
        return comfy_module.model_management.intermediate_device()
    except Exception:
        try:
            import torch
            if torch.cuda.is_available():
                return torch.device("cuda")
            return torch.device("cpu")
        except Exception:
            return "cpu"


def build_ltx_av_pipeline(*, positive, negative, width, height, aligned_frames,
                          fps, batch_size=1, generate_audio=True,
                          video_vae=None, audio_vae=None, image=None,
                          drive_audio=None, i2v_strength=1.0,
                          frame_rate_conditioning=True):
    """Build LTX 2.5 conditioned positive/negative + nested AV latent.

    Mirrors the LTX branch of the supplied auto conditioner: LTXVConditioning,
    EmptyLTXVLatentVideo, I2V frame conditioning, audio encode/empty latent and
    LTXVConcatAVLatent, with exact-geometry fallbacks when a node is missing.
    """
    import torch
    import comfy.model_management
    import comfy.nested_tensor
    import comfy.utils
    import comfy as comfy_module

    status = []
    device = _comfy_device(comfy_module)
    if frame_rate_conditioning:
        cond_cls = _get_node_class(["LTXVConditioning"])
        if cond_cls is not None:
            try:
                positive, negative = _call_comfy_node(
                    cond_cls, positive=positive, negative=negative,
                    frame_rate=float(fps),
                )
                status.append("cond=native")
            except Exception as error:
                warnings.warn(
                    f"[LTXFilm] LTXVConditioning fell back to metadata: {error}",
                    RuntimeWarning,
                )
                positive = _conditioning_set_values(
                    positive, {"frame_rate": float(fps)},
                )
                negative = _conditioning_set_values(
                    negative, {"frame_rate": float(fps)},
                )
                status.append("cond=helper")
        else:
            positive = _conditioning_set_values(
                positive, {"frame_rate": float(fps)},
            )
            negative = _conditioning_set_values(
                negative, {"frame_rate": float(fps)},
            )
            status.append("cond=helper")

    vid_cls = _get_node_class(["EmptyLTXVLatentVideo"])
    video_latent = None
    if vid_cls is not None:
        try:
            (video_latent,) = _call_comfy_node(
                vid_cls, width=int(width), height=int(height),
                length=int(aligned_frames), batch_size=int(batch_size),
            )
            video_latent = dict(video_latent)
            status.append("vid=native")
        except Exception as error:
            warnings.warn(
                f"[LTXFilm] EmptyLTXVLatentVideo fell back to geometry: {error}",
                RuntimeWarning,
            )
    if video_latent is None:
        latent_t = ((int(aligned_frames) - 1) // 8) + 1
        video_latent = {
            "samples": torch.zeros(
                [int(batch_size), 128, latent_t, max(1, int(height) // 32),
                 max(1, int(width) // 32)],
                dtype=torch.float32, device=device,
            ),
        }
        status.append("vid=exact_128ch")

    if image is not None and video_vae is not None:
        i2v_inplace_cls = _get_node_class(["LTXVImgToVideoInplace"])
        i2v_cls = _get_node_class(["LTXVImgToVideo"])
        applied_i2v = False
        if i2v_inplace_cls is not None:
            try:
                (video_latent,) = _call_comfy_node(
                    i2v_inplace_cls, vae=video_vae, image=image,
                    latent=video_latent, strength=float(i2v_strength),
                    bypass=False,
                )
                video_latent = dict(video_latent)
                applied_i2v = True
                status.append("i2v=inplace_native")
            except Exception as error:
                warnings.warn(
                    f"[LTXFilm] LTXVImgToVideoInplace failed: {error}",
                    RuntimeWarning,
                )
        if not applied_i2v and i2v_cls is not None:
            try:
                result = _call_comfy_node(
                    i2v_cls, positive=positive, negative=negative,
                    vae=video_vae, image=image, width=int(width),
                    height=int(height), length=int(aligned_frames),
                    batch_size=int(batch_size), strength=float(i2v_strength),
                )
                if len(result) >= 3:
                    positive, negative = result[0], result[1]
                    video_latent = dict(result[2])
                    applied_i2v = True
                    status.append("i2v=native")
            except Exception as error:
                warnings.warn(
                    f"[LTXFilm] LTXVImgToVideo failed: {error}", RuntimeWarning,
                )
        if not applied_i2v:
            try:
                pixels = comfy.utils.common_upscale(
                    image.movedim(-1, 1), int(width), int(height),
                    "bilinear", "center",
                ).movedim(1, -1)[..., :3]
                encoded = video_vae.encode(pixels)
                if isinstance(encoded, dict):
                    encoded = encoded.get("samples")
                encoded = encoded.to(
                    device=video_latent["samples"].device,
                    dtype=video_latent["samples"].dtype,
                )
                t_copy = min(int(video_latent["samples"].shape[2]),
                             int(encoded.shape[2]))
                video_latent["samples"] = video_latent["samples"].clone()
                video_latent["samples"][:, :, :t_copy] = encoded[:, :, :t_copy]
                mask = torch.ones(
                    (int(batch_size), 1,
                     int(video_latent["samples"].shape[2]), 1, 1),
                    dtype=torch.float32,
                    device=video_latent["samples"].device,
                )
                mask[:, :, :t_copy] = 1.0 - float(i2v_strength)
                video_latent["noise_mask"] = mask
                status.append("i2v=direct_mask")
            except Exception as error:
                warnings.warn(
                    f"[LTXFilm] direct I2V fallback failed: {error}",
                    RuntimeWarning,
                )

    audio_latent = None
    audio_encoded = False
    if drive_audio is not None and audio_vae is not None:
        audio_latent = _encode_audio_latent(
            audio_vae, drive_audio, torch, comfy_module,
        )
        if audio_latent is not None:
            try:
                samples = audio_latent["samples"]
                if not torch.is_tensor(samples):
                    samples = torch.as_tensor(samples)
                    audio_latent["samples"] = samples
                audio_latent["noise_mask"] = torch.zeros_like(samples)
                audio_encoded = True
                status.append("aud=encoded")
            except Exception as error:
                warnings.warn(
                    f"[LTXFilm] could not lock driving audio: {error}",
                    RuntimeWarning,
                )
                audio_latent = None
    if audio_latent is None and generate_audio and audio_vae is not None:
        audio_latent = _empty_audio_latent(
            audio_vae, torch, comfy_module, aligned_frames, fps, batch_size,
        )
        audio_encoded = True
        status.append("aud=empty")

    concat_cls = _get_node_class(["LTXVConcatAVLatent", "ConcatAVLatent"])
    packed_latent = None
    if audio_latent is not None:
        if concat_cls is not None:
            try:
                (packed_latent,) = _call_comfy_node(
                    concat_cls, video_latent=video_latent,
                    audio_latent=audio_latent,
                )
                packed_latent = dict(packed_latent)
                status.append("concat=native")
            except Exception as error:
                warnings.warn(
                    f"[LTXFilm] LTXVConcatAVLatent fell back to NestedTensor: {error}",
                    RuntimeWarning,
                )
        if packed_latent is None:
            packed_latent = _pack_nested_av(
                torch, comfy.nested_tensor, video_latent, audio_latent,
            )
            status.append("concat=nested_tensor")
    else:
        packed_latent = video_latent
        audio_latent = {
            "samples": torch.zeros(
                (int(batch_size), 8, 1, 16), dtype=torch.float32, device=device,
            ),
        }
        status.append("concat=video_only")

    return {
        "positive": positive,
        "negative": negative,
        "latent": packed_latent,
        "audio_latent": audio_latent,
        "audio_encoded": audio_encoded,
        "aligned_frames": int(aligned_frames),
        "status": " | ".join(status),
    }


def _prepare_av_noise(samples, seed):
    import comfy.sample
    import comfy.nested_tensor
    import torch

    try:
        noise = comfy.sample.prepare_noise(samples, seed, None)
        if getattr(samples, "is_nested", False):
            if not getattr(noise, "is_nested", False):
                raise TypeError("prepare_noise returned a plain tensor")
        return noise
    except Exception:
        video, audio = split_av_samples(samples)
        if audio is None:
            return comfy.sample.prepare_noise(samples, seed, None)
        video_noise = comfy.sample.prepare_noise(video, seed, None)
        audio_noise = comfy.sample.prepare_noise(audio, (int(seed) + 1) % (1 << 64), None)
        return comfy.nested_tensor.NestedTensor((video_noise, audio_noise))


def free_ltx_model_vram():
    """Free GPU memory before the LTX sampler, VAE decode or latent upscaler.

    ComfyUI's memory manager leaves Dynamic VRAM models resident when another
    Dynamic VRAM model loads. A 22B LTX model can then fill VRAM while the
    video VAE or the latent upscaler needs to load, which stalls the run at
    100% VRAM use. Free the GPU first: Dynamic VRAM models keep their RAM copy,
    other models unload fully.
    """
    try:
        import gc
        gc.collect()
    except Exception:
        pass
    try:
        import comfy.model_management as model_management
    except Exception:
        model_management = None
    if model_management is not None:
        try:
            loaded = getattr(model_management, "current_loaded_models", None)
            keep = []
            if loaded is not None:
                for loaded_model in list(loaded):
                    try:
                        model = getattr(loaded_model, "model", None)
                        if model is None:
                            continue
                        is_dead = getattr(loaded_model, "is_dead", None)
                        if callable(is_dead) and is_dead():
                            continue
                        is_dynamic = getattr(model, "is_dynamic", None)
                        if not (callable(is_dynamic) and is_dynamic()):
                            continue
                        offload = getattr(model, "offload_device", None)
                        unload = getattr(model, "partially_unload", None)
                        if offload is None or not callable(unload):
                            continue
                        unload(offload, 1e32)
                        keep.append(loaded_model)
                    except Exception:
                        continue
            free_memory = getattr(model_management, "free_memory", None)
            devices_fn = getattr(
                model_management, "get_all_torch_devices", None,
            )
            devices = []
            if callable(devices_fn):
                try:
                    devices = list(devices_fn())
                except Exception:
                    devices = []
            if not devices:
                get_device = getattr(
                    model_management, "get_torch_device", None,
                )
                if callable(get_device):
                    try:
                        devices = [get_device()]
                    except Exception:
                        devices = []
            if callable(free_memory) and devices:
                for device in devices:
                    try:
                        free_memory(1e30, device, keep_loaded=keep)
                    except Exception:
                        pass
            else:
                unload_all = getattr(
                    model_management, "unload_all_models", None,
                )
                if callable(unload_all):
                    unload_all()
            soft_empty = getattr(
                model_management, "soft_empty_cache", None,
            )
            if callable(soft_empty):
                soft_empty()
        except Exception:
            pass
    try:
        import torch
        cuda = getattr(torch, "cuda", None)
        if cuda is not None and cuda.is_available():
            cuda.empty_cache()
    except Exception:
        pass


def _scheduler_sigmas(model, scheduler, steps, denoise):
    import comfy.samplers
    steps = max(1, int(steps))
    denoise = float(denoise)
    if not 0.0 < denoise <= 1.0:
        raise ValueError("denoise must be greater than 0 and at most 1")
    getter = getattr(model, "get_model_object", None)
    model_sampling = None
    if callable(getter):
        try:
            model_sampling = getter("model_sampling")
        except Exception:
            model_sampling = None
    if model_sampling is None:
        base = getattr(model, "model", model)
        model_sampling = getattr(base, "model_sampling", None)
    if model_sampling is None:
        raise RuntimeError("[LTXFilm] the selected model has no model_sampling")
    if denoise >= 0.9999:
        return comfy.samplers.calculate_sigmas(
            model_sampling, scheduler, steps,
        ).cpu()
    schedule_steps = max(steps, int(steps / denoise))
    sigmas = comfy.samplers.calculate_sigmas(
        model_sampling, scheduler, schedule_steps,
    ).cpu()
    return sigmas[-(steps + 1):]


def run_ltx_shot(*, model, clip, video_vae, audio_vae, prompt, width, height,
                 aligned_frames, fps, seed, steps, sampler_name, scheduler,
                 denoise, negative_prompt="", image=None, drive_audio=None,
                 generate_audio=True, i2v_strength=1.0, batch_size=1):
    """Run one LTX 2.5 joint AV sampling pass and return its latent + streams."""
    import comfy.samplers
    import comfy.sample
    import comfy.utils
    import comfy.nested_tensor
    from . import ltx_film

    positive = encode_ltx_text(clip, prompt)
    negative = _make_negative(positive, clip, negative_prompt)
    built = build_ltx_av_pipeline(
        positive=positive, negative=negative,
        width=width, height=height, aligned_frames=aligned_frames,
        fps=fps, batch_size=batch_size, generate_audio=generate_audio,
        video_vae=video_vae, audio_vae=audio_vae, image=image,
        drive_audio=drive_audio, i2v_strength=i2v_strength,
    )
    positive = built["positive"]
    negative = built["negative"]
    latent = dict(built["latent"])
    samples = latent.get("samples")
    if samples is None:
        raise RuntimeError("[LTXFilm] the LTX conditioner returned no latent")

    try:
        samples = comfy.sample.fix_empty_latent_channels(
            model, samples,
            latent.get("downscale_ratio_spacial"),
            latent.get("downscale_ratio_temporal"),
        )
    except Exception as error:
        warnings.warn(
            f"[LTXFilm] fix_empty_latent_channels skipped: {error}",
            RuntimeWarning,
        )
    latent["samples"] = samples

    run_seed = int(seed) % (1 << 64)
    sigmas = _scheduler_sigmas(model, scheduler, steps, denoise)
    sampler = comfy.samplers.sampler_object(
        str(sampler_name or "euler"),
    )
    guider = None
    try:
        guider = comfy.samplers.CFGGuider(model)
        guider.set_cfg(1.0)
        guider.set_conds(positive, negative)
    except Exception:
        guider = None
    if guider is None:
        from comfy_extras.nodes_custom_sampler import BasicGuider
        guider = BasicGuider.execute(model, positive).args[0]

    print(
        "[LTXFilm] LTX 2.5 sampling: %dx%d, %d frame(s) at %.3g fps, "
        "%d step(s) %s/%s (denoise %.2f)..."
        % (int(width), int(height), int(aligned_frames), float(fps),
           int(steps), sampler_name, scheduler, float(denoise))
    )
    free_ltx_model_vram()
    noise = _prepare_av_noise(samples, run_seed)
    sampled = guider.sample(
        noise,
        samples,
        sampler,
        sigmas,
        denoise_mask=latent.get("noise_mask"),
        disable_pbar=not bool(getattr(
            comfy.utils, "PROGRESS_BAR_ENABLED", True,
        )),
        seed=run_seed,
    )
    free_ltx_model_vram()
    sampled_dict = {"samples": sampled}
    video_latent, _audio_latent = split_av_samples(sampled)
    if video_latent is None:
        raise RuntimeError("[LTXFilm] the LTX sampler returned no video latent")
    print(
        "[LTXFilm] LTX 2.5 pass: %dx%d, %d frame(s) at %.3g fps, %d step(s) "
        "%s/%s (denoise %.2f): %s"
        % (int(width), int(height), int(aligned_frames), float(fps),
           int(steps), sampler_name, scheduler, float(denoise), built["status"])
    )
    return {
        "frames": aligned_frames,
        "positive": positive,
        "negative": negative,
        "video_latent": video_latent,
        "sampled": sampled_dict,
        "audio_latent": built.get("audio_latent"),
    }


_LTX_UPSCALER_CACHE = {}


def _load_ltx_upscaler(model_name):
    """Load an LTX latent upscaler through ComfyUI's LATENT_UPSCALE_MODEL loader."""
    key = str(model_name or "")
    if key in _LTX_UPSCALER_CACHE:
        return _LTX_UPSCALER_CACHE[key]
    if not key or key.casefold() == "none":
        raise ValueError("select an LTX latent upscale model")
    loader = _get_node_class([
        "LatentUpscaleModelLoader",
        "LTXVLatentUpscaleModelLoader",
        "LTXVSpatialUpscalerLoader",
        "LTXVLatentUpsamplerLoader",
    ])
    if loader is None:
        # Last resort: find any node that takes a model_name and returns a
        # LATENT_UPSCALE_MODEL. ComfyUI names change between LTX releases.
        try:
            import nodes as comfy_nodes
            for name, cls in getattr(comfy_nodes, "NODE_CLASS_MAPPINGS", {}).items():
                if "ltx" not in str(name).lower() or "upscal" not in str(name).lower():
                    continue
                if "loader" not in str(name).lower():
                    continue
                loader = cls
                break
        except Exception:
            loader = None
    if loader is None:
        raise RuntimeError(
            "[FilmAuteurStudio] cannot load the LTX latent upscale model %s: "
            "the installed ComfyUI has no latent upscale model loader for LTX"
            % key
        )
    result = None
    for kwargs in (
        {"model_name": key},
        {"name": key},
        {"model": key},
    ):
        try:
            outputs = _call_comfy_node(loader, **kwargs)
            if outputs:
                result = outputs[0]
                break
        except Exception:
            continue
    if result is None:
        raise RuntimeError(
            "[FilmAuteurStudio] ComfyUI could not load the LTX latent upscale "
            "model %s" % key
        )
    _LTX_UPSCALER_CACHE[key] = result
    return result


def upscale_ltx_latent(samples, *, model_name, target_lat_h, target_lat_w, vae=None):
    """Apply an LTX latent upscaler to [B,C,T,H,W] and fit target latent size."""
    import torch
    import torch.nn.functional as F

    if samples is None or not hasattr(samples, "shape"):
        raise ValueError("[LTXFilm] LTX latent upscale needs a video latent")
    if len(samples.shape) != 5:
        raise ValueError(
            "[LTXFilm] LTX latent upscale expects [B,C,T,H,W]; received %s"
            % (tuple(samples.shape),)
        )
    src_h, src_w = int(samples.shape[-2]), int(samples.shape[-1])
    target_lat_h = max(src_h, int(target_lat_h))
    target_lat_w = max(src_w, int(target_lat_w))
    if (target_lat_h, target_lat_w) == (src_h, src_w):
        return samples.clone()

    # The sampling model and VAEs may still hold VRAM. ComfyUI's dynamic VRAM
    # manager leaves dynamic models resident for other dynamic models, which
    # can stall the upscaler load with VRAM at 100%.
    free_ltx_model_vram()
    loaded = _load_ltx_upscaler(model_name)
    # Current ComfyUI returns a CoreModelPatcher from LatentUpscaleModelLoader.
    # It must be loaded through model_management before its inner model runs;
    # calling the inner model directly skips Dynamic VRAM setup and can crash
    # or run out of memory. Older builds return a plain module.
    patcher = None
    for candidate in (loaded, getattr(loaded, "patcher", None)):
        if (candidate is not None
                and hasattr(candidate, "load_device")
                and callable(getattr(candidate, "model_dtype", None))
                and getattr(candidate, "model", None) is not None):
            patcher = candidate
            break
    if patcher is not None:
        target_model = patcher.model
    else:
        target_model = getattr(loaded, "model", loaded)
    if not callable(target_model):
        if hasattr(target_model, "upscale") and callable(target_model.upscale):
            target_model = target_model.upscale
        else:
            raise RuntimeError(
                "[FilmAuteurStudio] the LTX latent upscale model %s is not callable"
                % model_name
            )
    if patcher is not None:
        device = patcher.load_device
        try:
            dtype = patcher.model_dtype()
        except Exception:
            dtype = None
        try:
            import math
            import comfy.model_management as model_management
            memory_required = math.prod(
                int(value) for value in tuple(samples.shape)
            ) * 3000.0
            model_management.load_models_gpu(
                [patcher], memory_required=memory_required,
            )
        except Exception as error:
            raise RuntimeError(
                "[FilmAuteurStudio] could not load the LTX latent upscale "
                "model %s into memory: %s" % (model_name, error)
            ) from error
        target_model = getattr(patcher, "model", target_model)
        if dtype is None:
            try:
                dtype = next(target_model.parameters()).dtype
            except Exception:
                dtype = samples.dtype
    else:
        try:
            device = next(target_model.parameters()).device
        except Exception:
            device = samples.device
        try:
            dtype = next(target_model.parameters()).dtype
        except Exception:
            dtype = samples.dtype

    work = samples.to(device=device, dtype=dtype, copy=True)
    stats = None
    try:
        first_stage = getattr(vae, "first_stage_model", None)
        stats = getattr(first_stage, "per_channel_statistics", None)
    except Exception:
        stats = None
    try:
        if stats is not None and hasattr(stats, "un_normalize"):
            work = stats.un_normalize(work)
    except Exception:
        stats = None
    try:
        with torch.inference_mode():
            output = target_model(work)
    except TypeError:
        try:
            with torch.inference_mode():
                output = target_model(
                    work,
                    target_size=(int(samples.shape[2]), target_lat_h, target_lat_w),
                )
        except Exception as error:
            raise RuntimeError(
                "[FilmAuteurStudio] the LTX latent upscale model %s failed: %s"
                % (model_name, error)
            ) from error
    except Exception as error:
        raise RuntimeError(
            "[FilmAuteurStudio] the LTX latent upscale model %s failed: %s"
            % (model_name, error)
        ) from error
    if isinstance(output, dict):
        output = output.get("samples", output)
    if stats is not None and hasattr(stats, "normalize"):
        try:
            output = stats.normalize(output)
        except Exception:
            pass
    if not torch.is_tensor(output):
        output = torch.as_tensor(output)
    if len(output.shape) != 5:
        raise RuntimeError(
            "[FilmAuteurStudio] the LTX latent upscaler returned %s; expected "
            "[B,C,T,H,W]" % (tuple(output.shape),)
        )
    out_h, out_w = int(output.shape[-2]), int(output.shape[-1])
    if (out_h, out_w) != (target_lat_h, target_lat_w):
        temporal = int(output.shape[2])
        output = F.interpolate(
            output.float(),
            size=(temporal, target_lat_h, target_lat_w),
            mode="trilinear",
            align_corners=False,
        )
    output = output.to(device=samples.device, dtype=samples.dtype)
    if not bool(torch.isfinite(output).all().item()):
        raise RuntimeError(
            "[FilmAuteurStudio] the LTX latent upscaler returned NaN or Inf values"
        )
    # Decode of the upscaled latent runs next. Free the upscaler's VRAM first
    # so the video VAE decode has room.
    free_ltx_model_vram()
    return output


__all__ = [
    "FAMILY_H3", "FAMILY_LTX", "FAMILY_UNKNOWN",
    "align_ltx_frames", "build_ltx_av_pipeline", "detect_loaded_model_family",
    "encode_ltx_text", "latent_upscale_family", "ltx_latent_step_for_frame",
    "ltx_latent_step_geometry", "ltx_latent_step_range_for_frames",
    "ltx_video_frames_for_latents", "model_family_from_name",
    "resolve_model_family", "run_ltx_shot", "split_av_samples",
    "upscale_ltx_latent", "free_ltx_model_vram",
]
