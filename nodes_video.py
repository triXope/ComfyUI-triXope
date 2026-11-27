"""triXope ComfyUI nodes — Video assembly, trimming and upscaling.

Every node class in this module is registered in the pack's top-level
``__init__.py`` and appears in the ComfyUI node menu under ``triXope/video``.
The module also holds the private helpers those nodes need.
"""

from __future__ import annotations

# --- moved from video_upscale_dimensions.py ---------------------------------
import os
import torch
import comfy.model_management as model_management
import comfy.utils
import folder_paths
import numpy as np
from PIL import Image
import gc
import time

# Add the missing progress bar initialization function
def init_comfyui_progress():
    """
    Initialize ComfyUI progress bar system for this module.
    This function is called by ComfyUI's progress bar system.
    """
    pass  # No special initialization needed for our progress implementation

class Video_Upscale_To_Dimensions:
    """
    A memory-efficient implementation for upscaling video frames to specific dimensions
    using an upscale model with proper batch processing and memory management.
    """
    upscale_methods = ["nearest-exact", "bilinear", "area", "bicubic"]
    crop_behaviors = ["stretch", "crop"]
    
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
                    "model_name": (folder_paths.get_filename_list("upscale_models"), ),
                    "images": ("IMAGE",),
                    "width": ("INT", {"default": 1024, "min": 64, "max": 8192, "step": 8}),
                    "height": ("INT", {"default": 1024, "min": 64, "max": 8192, "step": 8}),
                    "crop_behavior": (s.crop_behaviors,),
                    "upscale_method": (s.upscale_methods,),
                    "device_strategy": (["auto", "load_unload_each_frame", "keep_loaded", "cpu_only"], {"default": "auto"})
                }}
    
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "upscale_video"
    CATEGORY = "triXope/video"
    
    # ComfyUI progress bar integration
    def __init__(self):
        self.steps = 0
        self.step = 0
    
    # Important: ComfyUI looks for this method to track progress
    def get_progress_execution(self):
        if self.steps > 0:
            return self.step, self.steps
        return 0, 1
    
    def upscale_video(self, model_name, images, width, height, crop_behavior, upscale_method, device_strategy="auto"):
        """
        Upscale a sequence of images (video frames) efficiently to target dimensions.
        """
        # Load the upscale model
        upscale_model_path = folder_paths.get_full_path("upscale_models", model_name)
        upscale_model = self.load_upscale_model(upscale_model_path)
        
        # Determine the right strategy
        device = model_management.get_torch_device()
        if device_strategy == "auto":
            if torch.cuda.is_available():
                total_memory = torch.cuda.get_device_properties(0).total_memory
                reserved_memory = torch.cuda.memory_reserved(0)
                
                if (total_memory - reserved_memory) / total_memory > 0.5:
                    device_strategy = "keep_loaded"
                else:
                    device_strategy = "load_unload_each_frame"
            else:
                device_strategy = "cpu_only"
        
        # Map crop_behavior to ComfyUI's internal crop method
        # "stretch" uses "disabled", "crop" uses "center"
        crop_method = "center" if crop_behavior == "crop" else "disabled"

        # Get dimensions
        num_frames = images.shape[0]
        old_height = images.shape[1]
        old_width = images.shape[2]
        new_width = width
        new_height = height
        
        # Initialize progress tracking
        self.steps = num_frames
        self.step = 0
        
        print(f"Processing video: {num_frames} frames from {old_width}x{old_height} to {new_width}x{new_height} with {device_strategy} strategy")
        
        # Strategy-based upscaling (always batch_size of 1 for simplicity)
        if device_strategy == "cpu_only":
            upscale_model = upscale_model.to("cpu")
            result_frames = self._upscale_on_cpu(upscale_model, images, upscale_method, new_width, new_height, crop_method)
        elif device_strategy == "keep_loaded":
            upscale_model = upscale_model.to(device)
            result_frames = self._upscale_batch_keep_loaded(upscale_model, images, device, upscale_method, new_width, new_height, crop_method)
        else:  # "load_unload_each_frame"
            result_frames = self._upscale_batch_load_unload(upscale_model, images, device, upscale_method, new_width, new_height, crop_method)
        
        # Stack frames back into a single tensor
        return (torch.stack(result_frames),)
    
    def load_upscale_model(self, model_path):
        """Load the upscale model from the given path"""
        from comfy_extras.chainner_models import model_loading
        
        sd = comfy.utils.load_torch_file(model_path)
        upscale_model = model_loading.load_state_dict(sd).eval()
        
        # Free up memory
        del sd
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            
        return upscale_model
    
    def _upscale_on_cpu(self, upscale_model, images, upscale_method, new_width, new_height, crop_method):
        """Process all frames on CPU to minimize VRAM usage"""
        result_frames = []
        start_time = time.time()
        
        for i in range(images.shape[0]):
            frame = images[i:i+1]
            in_img = frame.movedim(-1, -3)
            
            s = comfy.utils.tiled_scale(in_img, lambda a: upscale_model(a), tile_x=64, tile_y=64, overlap=8, upscale_amount=upscale_model.scale)
            
            upscaled = torch.clamp(s.movedim(-3, -1), min=0, max=1.0)
            samples = upscaled.movedim(-1, 1)
            s = comfy.utils.common_upscale(samples, new_width, new_height, upscale_method, crop=crop_method)
            s = s.movedim(1, -1)
            
            result_frames.append(s[0])
            self.step += 1
            
            elapsed = time.time() - start_time
            eta = (elapsed / self.step * (self.steps - self.step)) if self.step > 0 else 0
            elapsed_str = time.strftime("%H:%M:%S", time.gmtime(elapsed))
            eta_str = time.strftime("%H:%M:%S", time.gmtime(eta))
            percent = (self.step / self.steps) * 100
            print(f"\r\033[32m|{'█' * int(percent/5)}{' ' * (20-int(percent/5))}| {self.step}/{self.steps} [{percent:.1f}%] - {elapsed_str}<{eta_str}\033[0m", end="", flush=True)
            
            del in_img, s, upscaled, samples
            gc.collect()
        
        print()
        return result_frames
    
    def _upscale_batch_keep_loaded(self, upscale_model, images, device, upscale_method, new_width, new_height, crop_method):
        """Keep model on GPU for entire processing (highest VRAM usage but fastest)"""
        result_frames = []
        start_time = time.time()
        
        for i in range(images.shape[0]):
            frame = images[i:i+1]
            in_img = frame.movedim(-1, -3).to(device)
            
            s = comfy.utils.tiled_scale(in_img, lambda a: upscale_model(a), tile_x=128, tile_y=128, overlap=8, upscale_amount=upscale_model.scale)
            
            upscaled = torch.clamp(s.movedim(-3, -1), min=0, max=1.0)
            samples = upscaled.movedim(-1, 1)
            s = comfy.utils.common_upscale(samples, new_width, new_height, upscale_method, crop=crop_method)
            s = s.movedim(1, -1).cpu()
            
            result_frames.append(s[0])
            self.step += 1
            
            elapsed = time.time() - start_time
            eta = (elapsed / self.step * (self.steps - self.step)) if self.step > 0 else 0
            elapsed_str = time.strftime("%H:%M:%S", time.gmtime(elapsed))
            eta_str = time.strftime("%H:%M:%S", time.gmtime(eta))
            percent = (self.step / self.steps) * 100
            print(f"\r\033[32m|{'█' * int(percent/5)}{' ' * (20-int(percent/5))}| {self.step}/{self.steps} [{percent:.1f}%] - {elapsed_str}<{eta_str}\033[0m", end="", flush=True)
            
            del in_img, s, upscaled, samples
            torch.cuda.empty_cache()
        
        print()
        return result_frames
    
    def _upscale_batch_load_unload(self, upscale_model, images, device, upscale_method, new_width, new_height, crop_method):
        """Load model to GPU for each frame batch, then move back to CPU (balanced approach)"""
        result_frames = []
        start_time = time.time()
        
        for i in range(images.shape[0]):
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            upscale_model = upscale_model.to(device)
            
            frame = images[i:i+1]
            in_img = frame.movedim(-1, -3).to(device)
            
            s = comfy.utils.tiled_scale(in_img, lambda a: upscale_model(a), tile_x=96, tile_y=96, overlap=8, upscale_amount=upscale_model.scale)
            
            upscaled = torch.clamp(s.movedim(-3, -1), min=0, max=1.0)
            samples = upscaled.movedim(-1, 1)
            s = comfy.utils.common_upscale(samples, new_width, new_height, upscale_method, crop=crop_method)
            s = s.movedim(1, -1).cpu()
            
            result_frames.append(s[0])
            self.step += 1
            
            elapsed = time.time() - start_time
            eta = (elapsed / self.step * (self.steps - self.step)) if self.step > 0 else 0
            elapsed_str = time.strftime("%H:%M:%S", time.gmtime(elapsed))
            eta_str = time.strftime("%H:%M:%S", time.gmtime(eta))
            percent = (self.step / self.steps) * 100
            print(f"\r\033[32m|{'█' * int(percent/5)}{' ' * (20-int(percent/5))}| {self.step}/{self.steps} [{percent:.1f}%] - {elapsed_str}<{eta_str}\033[0m", end="", flush=True)

            del in_img, s, upscaled, samples
            upscale_model = upscale_model.to("cpu")
            
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        print()
        return result_frames

# --- moved from minimax_h3_av_concat.py:MultiClipTrimmer --------------------
import torch

class MultiClipTrimmer:
    """
    Trims concatenated image and audio batches down to an exact target duration 
    per clip segment. Automatically calculates any excess frames (e.g. 362 - 360 = 2)
    and drops them from the START of each shot to eliminate VAE warmup degradation.
    """
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "clip_count": ("INT", {"default": 2, "min": 1, "max": 64, "step": 1}),
                "clip_duration": ("FLOAT", {"default": 15.0, "min": 0.1, "max": 600.0, "step": 0.1}),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.01}),
            },
            "optional": {
                "audio": ("AUDIO",),
            }
        }

    RETURN_TYPES = ("IMAGE", "AUDIO")
    RETURN_NAMES = ("images", "audio")
    FUNCTION = "trim_clips"
    CATEGORY = "triXope/video"

    def trim_clips(self, images: torch.Tensor, clip_count: int, clip_duration: float, fps: float, audio: dict = None):
        target_frames_per_clip = int(round(clip_duration * fps))
        total_frames = images.shape[0]
        raw_frames_per_clip = total_frames // clip_count

        trimmed_images_list = []
        for i in range(clip_count):
            segment_start = i * raw_frames_per_clip
            segment_end = (i + 1) * raw_frames_per_clip if i < clip_count - 1 else total_frames
            segment_len = segment_end - segment_start

            # Automatically calculate excess frames for this shot and trim them from the HEAD
            excess_frames = max(0, segment_len - target_frames_per_clip)
            start_idx = segment_start + excess_frames
            end_idx = start_idx + min(target_frames_per_clip, segment_len - excess_frames)

            trimmed_images_list.append(images[start_idx:end_idx])

        out_images = torch.cat(trimmed_images_list, dim=0)

        out_audio = None
        if audio is not None and "waveform" in audio:
            waveform = audio["waveform"]
            sample_rate = audio.get("sample_rate", 44100)
            target_samples_per_clip = int(round(clip_duration * sample_rate))
            total_samples = waveform.shape[-1]
            raw_samples_per_clip = total_samples // clip_count

            trimmed_audio_list = []
            for i in range(clip_count):
                segment_start_s = i * raw_samples_per_clip
                segment_end_s = (i + 1) * raw_samples_per_clip if i < clip_count - 1 else total_samples
                segment_len_s = segment_end_s - segment_start_s

                # Automatically calculate excess audio samples and trim them from the HEAD
                excess_samples = max(0, segment_len_s - target_samples_per_clip)
                start_s = segment_start_s + excess_samples
                end_s = start_s + min(target_samples_per_clip, segment_len_s - excess_samples)

                if waveform.ndim == 3:
                    trimmed_audio_list.append(waveform[:, :, start_s:end_s])
                elif waveform.ndim == 2:
                    trimmed_audio_list.append(waveform[:, start_s:end_s])
                else:
                    trimmed_audio_list.append(waveform[start_s:end_s])

            out_waveform = torch.cat(trimmed_audio_list, dim=-1)
            out_audio = {
                "waveform": out_waveform,
                "sample_rate": sample_rate
            }

        return (out_images, out_audio)

# --- moved from filmauteur_ltx.py:LTXVPostSliceAV ---------------------------
class LTXVPostSliceAV:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "drop_first_n_frames": ("INT", {"default": 9, "min": 0, "max": 99999, "step": 1, "tooltip": "Exact number of video frames to drop from the beginning."}),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.01, "tooltip": "Must match your generation FPS to calculate the audio sync."}),
            },
            "optional": {
                "audio": ("AUDIO",),
            }
        }

    RETURN_TYPES = ("IMAGE", "AUDIO")
    RETURN_NAMES = ("images", "audio")
    FUNCTION = "slice_av"
    CATEGORY = "triXope/video"

    def slice_av(self, images, drop_first_n_frames, fps, audio=None):
        num_frames = images.shape[0]
        
        if drop_first_n_frames >= num_frames:
            print(f"LTXV Custom Warning: Trying to drop {drop_first_n_frames} frames but only {num_frames} exist. Returning the last frame to prevent a crash.")
            sliced_images = images[-1:] 
        elif drop_first_n_frames > 0:
            sliced_images = images[drop_first_n_frames:]
            print(f"LTXV Custom: Successfully sliced {drop_first_n_frames} video frames.")
        else:
            sliced_images = images

        sliced_audio = None
        
        if audio is not None:
            waveform = audio.get("waveform")
            sample_rate = audio.get("sample_rate")
            
            if waveform is not None and sample_rate is not None:
                time_to_drop_seconds = drop_first_n_frames / fps
                samples_to_drop = int(time_to_drop_seconds * sample_rate)
                
                total_samples = waveform.shape[-1]
                
                if samples_to_drop >= total_samples:
                    print(f"LTXV Custom Warning: Trying to drop {samples_to_drop} audio samples but only {total_samples} exist.")
                    empty_waveform = torch.zeros((waveform.shape[0], waveform.shape[1], 1), device=waveform.device, dtype=waveform.dtype)
                    sliced_audio = {"waveform": empty_waveform, "sample_rate": sample_rate}
                elif samples_to_drop > 0:
                    sliced_waveform = waveform[..., samples_to_drop:]
                    sliced_audio = {"waveform": sliced_waveform, "sample_rate": sample_rate}
                    print(f"LTXV Custom: Successfully sliced {samples_to_drop} audio samples ({time_to_drop_seconds:.3f} seconds).")
                else:
                    sliced_audio = audio
            else:
                sliced_audio = audio

        return (sliced_images, sliced_audio)

# --- moved from nodes.py:VideoPreview ---------------------------------------
class triXope_VideoPreview:
    @classmethod
    def INPUT_TYPES(s):
        target_dir = os.path.join(folder_paths.get_input_directory(), "_film\\output\\video")
        video_list = []

        if os.path.exists(target_dir):
            for root, dirs, files in os.walk(target_dir):
                for file in files:
                    if file.lower().endswith(('.mp4', '.mov', '.avi', '.webm')):
                        video_list.append(file)

        return {"required": {"video": ("STRING",),}}

    RETURN_TYPES = ()
    OUTPUT_NODE = True
    FUNCTION = "execute"
    CATEGORY = "triXope/video"

    def execute(self, video):
        video_path = os.path.join(folder_paths.get_input_directory(), "_film\\output\\video", video)
        video_name = os.path.basename(video_path)
        video_path_name = os.path.dirname(video_path)
        print(f"Selected video: {video_name}")
        print(f"Full video path: {video_path}")
        return {"ui": {"video": [video_name, video_path_name]}}

__all__ = [
    "Video_Upscale_To_Dimensions",
    "MultiClipTrimmer",
    "LTXVPostSliceAV",
    "triXope_VideoPreview",
]
