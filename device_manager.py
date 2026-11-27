import torch
import logging
import psutil
import comfy.model_management as mm

logger = logging.getLogger("AutoMultiGPU")
logger.setLevel(logging.INFO)
if not logger.handlers:
    ch = logging.StreamHandler()
    ch.setFormatter(logging.Formatter("[AutoMultiGPU] %(message)s"))
    logger.addHandler(ch)

def _mps_available():
    """True when this build has MPS and ComfyUI itself runs on it.

    A ComfyUI started with ``--cpu`` keeps the whole graph on the CPU, so the
    MPS device is only offered when ComfyUI chose it; otherwise models would be
    moved to a GPU the rest of the graph is not using.
    """
    backend = getattr(getattr(torch, "backends", None), "mps", None)
    if backend is None or not backend.is_available():
        return False
    try:
        return mm.get_torch_device().type == "mps"
    except Exception:
        return True


def get_available_devices():
    """Returns a list of all available devices (e.g. ['cuda:0', 'cuda:1', 'cpu']).

    CUDA/ROCm GPUs come first (AMD GPUs running through ROCm report
    themselves as cuda:N), then the Apple Silicon MPS device, then cpu, so the
    first entry is always the device to compute on.
    """
    devices = []
    cuda = getattr(torch, "cuda", None)
    if cuda is not None and cuda.is_available():
        for i in range(cuda.device_count()):
            devices.append(f"cuda:{i}")
    if _mps_available():
        devices.append("mps")
    devices.append("cpu")
    return devices


def preferred_device(devices=None):
    """The device to compute on: first CUDA/ROCm GPU, then MPS, then cpu."""
    names = list(devices) if devices is not None else get_available_devices()
    for name in names:
        if str(name).startswith("cuda:"):
            return str(name)
    if "mps" in names:
        return "mps"
    return "cpu"

def get_gpu_status():
    """
    Queries real-time GPU statistics (Total VRAM, Free VRAM, Allocated VRAM, Name).
    Returns a dict keyed by device string (e.g. 'cuda:0', or 'mps' on Apple
    Silicon, where the GPU shares system memory and the free figure is the
    recommended working set less what torch has allocated).
    """
    status = {}
    cuda = getattr(torch, "cuda", None)

    for i in range(cuda.device_count() if cuda is not None and cuda.is_available() else 0):
        dev_name = f"cuda:{i}"
        try:
            free_bytes, total_bytes = torch.cuda.mem_get_info(i)
            props = torch.cuda.get_device_properties(i)
            allocated_bytes = torch.cuda.memory_allocated(i)
            status[dev_name] = {
                "index": i,
                "name": props.name,
                "total_gb": round(total_bytes / (1024 ** 3), 2),
                "free_gb": round(free_bytes / (1024 ** 3), 2),
                "allocated_gb": round(allocated_bytes / (1024 ** 3), 2),
            }
        except Exception as e:
            logger.warning(f"Error querying {dev_name}: {e}")

    if _mps_available():
        try:
            total_bytes = int(psutil.virtual_memory().total)
            mps = getattr(torch, "mps", None)
            allocated_bytes = int(
                getattr(mps, "current_allocated_memory", lambda: 0)()
            )
            budget = int(
                getattr(mps, "recommended_max_memory", lambda: total_bytes)()
            )
            status["mps"] = {
                "index": 0,
                "name": "Apple Silicon GPU (MPS)",
                "total_gb": round(total_bytes / (1024 ** 3), 2),
                "free_gb": round(max(0, budget - allocated_bytes) / (1024 ** 3), 2),
                "allocated_gb": round(allocated_bytes / (1024 ** 3), 2),
            }
        except Exception as e:
            logger.warning(f"Error querying mps: {e}")
    return status

def select_optimal_devices(mode="Auto: UNet GPU0 / Encoders GPU1", manual_unet=None, manual_clip=None, manual_vae=None):
    """
    Determines optimal device mapping for (UNet, CLIP, VAE) based on the chosen strategy.
    
    Strategies:
    - 'Auto: UNet GPU0 / Encoders GPU1': UNet on cuda:0, CLIP/VAE on cuda:1.
    - 'Auto: Balanced Free VRAM': Heaviest component (UNet) goes to the GPU with most free VRAM.
    - 'Auto: Split Video (GPU0 Sampler / GPU1 VAE)': GPU0 for Sampler/UNet, GPU1 dedicated for VAE.
    - 'Manual Override': Uses manual_unet, manual_clip, manual_vae.

    With fewer than two CUDA/ROCm GPUs — one GPU, Apple Silicon MPS, or a CPU
    build — every component goes on the one compute device that exists, and a
    manual choice this build does not offer (such as the saved 'cuda:1'
    default) falls back to it instead of the cpu.
    """
    devs = get_available_devices()
    cuda_devs = [d for d in devs if d.startswith("cuda:")]
    num_gpus = len(cuda_devs)

    if num_gpus < 2 or mode == "Manual Override":
        primary = preferred_device(devs)
        unet_dev = manual_unet if manual_unet in devs else primary
        clip_dev = manual_clip if manual_clip in devs else primary
        vae_dev = manual_vae if manual_vae in devs else primary
        return unet_dev, clip_dev, vae_dev

    gpu_stats = get_gpu_status()

    if mode == "Auto: Balanced Free VRAM" and gpu_stats:
        # Sort GPUs by free memory descending
        sorted_gpus = sorted(gpu_stats.keys(), key=lambda k: gpu_stats[k]["free_gb"], reverse=True)
        primary_gpu = sorted_gpus[0]
        secondary_gpu = sorted_gpus[1] if len(sorted_gpus) > 1 else sorted_gpus[0]
        
        unet_dev = primary_gpu
        clip_dev = secondary_gpu
        vae_dev = secondary_gpu
    elif mode == "Auto: Split Video (GPU0 Sampler / GPU1 VAE)":
        unet_dev = "cuda:0"
        clip_dev = "cuda:0"
        vae_dev = "cuda:1"
    else:
        # Default: "Auto: UNet GPU0 / Encoders GPU1"
        unet_dev = "cuda:0"
        clip_dev = "cuda:1"
        vae_dev = "cuda:1"

    logger.info(
        f"Auto Distribution Strategy '{mode}' applied:\n"
        f"  - MODEL (UNet/DiT)  -> {unet_dev} (Free: {gpu_stats.get(unet_dev, {}).get('free_gb', '?')} GB)\n"
        f"  - CLIP (TextEnc)   -> {clip_dev} (Free: {gpu_stats.get(clip_dev, {}).get('free_gb', '?')} GB)\n"
        f"  - VAE (Decode/Enc) -> {vae_dev} (Free: {gpu_stats.get(vae_dev, {}).get('free_gb', '?')} GB)"
    )

    return unet_dev, clip_dev, vae_dev
