import torch
import gc
from diffusers import (
    StableDiffusionPipeline,
    StableDiffusionInpaintPipeline,
    EulerAncestralDiscreteScheduler,
    PNDMScheduler,
    DPMSolverMultistepScheduler,
    DDIMScheduler
)
from PIL import Image, ImageFilter, ImageDraw

# MODEL LOADER (JANGAN DIUBAH)
def load_models_cached():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"Loading models to {device}")

    pipe_txt2img = StableDiffusionPipeline.from_pretrained(
        "stable-diffusion-v1-5/stable-diffusion-v1-5", torch_dtype=dtype
    )
    pipe_inpaint = StableDiffusionInpaintPipeline.from_pretrained(
        "stable-diffusion-v1-5/stable-diffusion-inpainting", torch_dtype=dtype
    )

    if device == "cuda":
        pipe_txt2img.enable_model_cpu_offload()
        pipe_inpaint.enable_model_cpu_offload()
    else:
        pipe_txt2img.to(device)
        pipe_inpaint.to(device)

    return pipe_txt2img, pipe_inpaint

# Ini mencegah error "Function not found" jika hanya mengerjakan Basic
def flush_memory(): pass
def set_scheduler(pipe, name): return pipe
def run_inpainting(pipe, img, mask, prompt, strength): return None
def prepare_outpainting(img, expand=128): return img, None

def generate_image(pipe, prompt, neg_prompt, seed, steps, cfg, num_images=1, scheduler_name="Euler A"):

    ### MULAI CODE ###

    # Setup Generator (Seed)
    generator = torch.Generator(device=pipe.device).manual_seed(int(seed))

    # Generate gambar standard
    image = pipe(
        prompt=prompt,
        negative_prompt=neg_prompt,
        generator=generator,
        guidance_scale=float(cfg),
        num_inference_steps=int(steps)
    ).images[0]

    ### SELESAI CODE ###

    # Kembalikan dalam bentuk List agar kompatibel dengan UI (List isi 1 gambar)
    return [image]

# Implementasi pembersihan RAM GPU
def flush_memory():

    ### MULAI CODE ###

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    ### SELESAI CODE ###

    print("Memory Flushed!")

# Ganti scheduler sesuai input
def set_scheduler(pipe, scheduler_name):

    ### MULAI CODE ###

    cfg_sched = pipe.scheduler.config
    if scheduler_name == "PNDM":
        pipe.scheduler = PNDMScheduler.from_config(cfg_sched)
    elif scheduler_name == "Euler A":
        pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(cfg_sched)
    elif scheduler_name == "DPM++":
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(cfg_sched, algorithm_type="dpmsolver++")
    elif scheduler_name == "DDIM":
        pipe.scheduler = DDIMScheduler.from_config(cfg_sched)
    else:
        raise ValueError(f"Scheduler tidak dikenal: {scheduler_name}")

    ### SELESAI CODE ###

    return pipe

# Definisikan ulang fungsi generate_image dan tambahkan parameter untuk batch inference
def generate_image(pipe, prompt, neg_prompt, seed, steps, cfg, num_images=1, scheduler_name="Euler A"):

    ### MULAI CODE ###

    # Set Scheduler
    pipe = set_scheduler(pipe, scheduler_name)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    generators = [torch.Generator(device=device).manual_seed(int(seed) + i) for i in range(int(num_images))]

    # Generate Batch
    result = pipe(
        prompt=[prompt] * int(num_images),
        negative_prompt=[neg_prompt] * int(num_images) if neg_prompt else None,
        generator=generators,
        guidance_scale=float(cfg),
        num_inference_steps=int(steps)
    ).images

    ### SELESAI CODE ###

    return result

def run_inpainting(pipe, image, mask, prompt, strength, num_inference_steps=50):
    # Pastikan konversi RGB/L dan Resize Mask (Nearest)
    if image.mode != "RGB": image = image.convert("RGB")
    if mask.mode != "L": mask = mask.convert("L")

    # Resize Mask agar tajam
    if image.size != mask.size:
        mask = mask.resize(image.size, resample=Image.NEAREST)

    result = pipe(
        prompt=prompt,
        image=image,
        mask_image=mask,
        strength=float(strength),
        num_inference_steps=int(num_inference_steps),
        width=image.size[0],
        height=image.size[1]
    ).images[0]

    return result

def prepare_outpainting(image, expand_pixels=128, direction="all"):

    ### MULAI CODE ###
    if direction not in {"all", "top", "bottom", "left", "right"}:
        raise ValueError("Arah outpainting tidak dikenal")
    if expand_pixels <= 0 or expand_pixels % 8:
        raise ValueError("expand_pixels harus kelipatan 8 yang positif")
    w, h = image.size
    pad_l = expand_pixels if direction in {"all", "left"} else 0
    pad_r = expand_pixels if direction in {"all", "right"} else 0
    pad_t = expand_pixels if direction in {"all", "top"} else 0
    pad_b = expand_pixels if direction in {"all", "bottom"} else 0
    new_w = w + pad_l + pad_r
    new_h = h + pad_t + pad_b

    # Safety: Resolusi kelipatan 8
    new_w -= (new_w % 8)
    new_h -= (new_h % 8)

    ### SELESAI CODE ###

    paste_x, paste_y = pad_l, pad_t
    canvas = image.resize((new_w, new_h), Image.Resampling.BICUBIC).filter(
        ImageFilter.GaussianBlur(radius=50)
    )
    if direction == "top":
        canvas.paste(image.crop((0, 0, w, expand_pixels)).transpose(Image.Transpose.FLIP_TOP_BOTTOM), (0, 0))
    elif direction == "bottom":
        canvas.paste(image.crop((0, h - expand_pixels, w, h)).transpose(Image.Transpose.FLIP_TOP_BOTTOM), (0, h))
    elif direction == "left":
        canvas.paste(image.crop((0, 0, expand_pixels, h)).transpose(Image.Transpose.FLIP_LEFT_RIGHT), (0, 0))
    elif direction == "right":
        canvas.paste(image.crop((w - expand_pixels, 0, w, h)).transpose(Image.Transpose.FLIP_LEFT_RIGHT), (w, 0))
    canvas.paste(image.convert("RGB"), (paste_x, paste_y))

    # Masker (Putih = Edit, Hitam = Keep)
    mask = Image.new("L", (new_w, new_h), 255)
    inner_box = Image.new("L", (w, h), 0)

    ### MULAI CODE ###

    mask.paste(inner_box, (paste_x, paste_y))
    overlap = min(16, expand_pixels // 2)
    draw = ImageDraw.Draw(mask)
    if direction in {"top", "all"}:
        draw.rectangle((0, 0, new_w - 1, pad_t + overlap - 1), fill=255)
    if direction in {"bottom", "all"}:
        draw.rectangle((0, pad_t + h - overlap, new_w - 1, new_h - 1), fill=255)
    if direction in {"left", "all"}:
        draw.rectangle((0, 0, pad_l + overlap - 1, new_h - 1), fill=255)
    if direction in {"right", "all"}:
        draw.rectangle((pad_l + w - overlap, 0, new_w - 1, new_h - 1), fill=255)

    ### SELESAI CODE ###

    return canvas, mask


def run_outpainting(pipe, image, prompt, expand_pixels=64):
    result = image.convert("RGB")
    for direction in ("top", "bottom", "left", "right"):
        canvas, mask = prepare_outpainting(result, expand_pixels, direction)
        generated = run_inpainting(pipe, canvas, mask, prompt, 0.55, 30)
        result = Image.composite(
            generated, canvas, mask.filter(ImageFilter.GaussianBlur(radius=5))
        )
    return result
