# Diffusion Image Lab

**StudioAI** is a Streamlit image lab for text-to-image generation, inpainting, and outpainting. It uses Stable Diffusion 1.5 through Hugging Face Diffusers. The project explores inference settings and image editing; it does **not** train or fine-tune model weights.

## Examples

| Inpainting | Outpainting |
|---|---|
| ![Before and after inpainting](assets/inpainting-example.png) | ![One-sided outpainting result](assets/outpainting-example.png) |

A short screen recording is available in [`Demo_StudioAI_BFGAI_Oktavian_Prasetya_Adi.mp4`](Demo_StudioAI_BFGAI_Oktavian_Prasetya_Adi.mp4).

## Run locally

Use a Python environment with PyTorch support suitable for your machine:

```bash
python -m venv .venv
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The first run downloads the model files referenced in `logic.py`. A CUDA GPU is recommended; CPU execution can be slow. Model availability and use are subject to their upstream terms.

## Repository contents

- `app.py`: Streamlit interface for generation and editing.
- `logic.py`: model loading, scheduler selection, image generation, inpainting, and outpainting.
- `assets/`: selected screenshots from the original project.

Model checkpoints, caches, temporary images, and submission archives are excluded from this repository.
