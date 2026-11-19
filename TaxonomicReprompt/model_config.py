"""
=============================================================================
Model Configuration Module - TaxonomicReprompt Platform
=============================================================================

This module defines model configurations for various text-to-image (TTI)
diffusion models from Hugging Face. It provides a centralized registry of
supported models and their initialization pipelines.

Supported Models:
- FLUX.1-dev (Black Forest Labs)
- FLUX.1-Krea-dev (Black Forest Labs)
- Stable Diffusion 3.5 Large (Stability AI)
- HunyuanImage-2.1 (Tencent)
- Z-Image-Turbo (Tongyi-MAI)
- Fibo-lite (BriaAI)
- Qwen-Image (Alibaba)
- Qwen-Image-2512 (Alibaba)

Author: Sergio Levy Nobre dos Santos - Universidade Federal do Ceará - UFC - Fortaleza, Ceará, Brazil
License: Academic Research
"""

import torch
from huggingface_hub import login
import os

# =============================================================================
# AUTHENTICATION - Hugging Face Hub
# =============================================================================
# Store your Hugging Face API token here. This token is required to access
# gated models on the Hugging Face Hub. Generate it at:
# https://huggingface.co/settings/tokens

from dotenv import load_dotenv

# 1. Load environment variables from the .env file
load_dotenv()

# 2. Retrieve the token securely
hf_token = os.getenv("HF_TOKEN")
login(token = hf_token)


# =============================================================================
# MODEL CONFIGURATION CLASS
# =============================================================================

class ModelConfig:
    """
    Static class providing factory methods for instantiating diffusion pipelines.
    
    Each method follows the pattern:
    1. Import the necessary pipeline class from diffusers
    2. Configure device placement (GPU/CPU) and dtype
    3. Load the pre-trained model with authentication token
    4. Return the ready-to-use pipeline
    
    Methods are designed to be callable and return fully initialized pipelines.
    """

    @staticmethod
    def pip_fibo():
        """
        Initialize the BriaAI Fibo-lite model.
        
        Model: Fibo-lite (Lightweight text-to-image model)
        Pipeline: BriaFiboPipeline
        Reference: https://huggingface.co/briaai/Fibo-lite
        
        Returns:
            BriaFiboPipeline: Initialized and device-ready pipeline
        """
        from diffusers import BriaFiboPipeline
        
        # Determine data type and device placement
        torch_dtype = torch.float16
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Load the pre-trained model from Hugging Face
        pipe = BriaFiboPipeline.from_pretrained(
            "briaai/Fibo-lite",
            torch_dtype=torch_dtype,
            token=hf_token
        )
        
        # Move pipeline to GPU/CPU
        pipe.to(device)
        return pipe

    @staticmethod
    def pip_SD3_5():
        """
        Initialize Stable Diffusion 3.5 Large with 4-bit quantization.
        
        Model: Stable Diffusion 3.5 Large (Advanced text-to-image model)
        Pipeline: StableDiffusion3Pipeline
        Reference: https://huggingface.co/stabilityai/stable-diffusion-3.5-large
        
        This implementation uses 4-bit quantization (NF4) to reduce memory usage
        while maintaining output quality. This is essential for running the model
        on consumer GPUs with limited VRAM.
        
        Returns:
            StableDiffusion3Pipeline: Quantized and optimized pipeline
        """
        from diffusers import BitsAndBytesConfig, SD3Transformer2DModel
        from diffusers import StableDiffusion3Pipeline

        model_id = "stabilityai/stable-diffusion-3.5-large"

        # Configure 4-bit quantization to reduce VRAM usage
        nf4_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",  # Use NF4 (normalized float 4-bit) quantization
            bnb_4bit_compute_dtype=torch.bfloat16  # Compute in bfloat16 for stability
        )
        
        # Load the transformer component with quantization
        model_nf4 = SD3Transformer2DModel.from_pretrained(
            model_id,
            subfolder="transformer",
            quantization_config=nf4_config,
            torch_dtype=torch.bfloat16,
            token=hf_token
        )

        # Load the full pipeline with the quantized transformer
        pipeline = StableDiffusion3Pipeline.from_pretrained(
            model_id,
            transformer=model_nf4,
            torch_dtype=torch.bfloat16,
            token=hf_token
        )
        
        # Enable CPU offloading to further reduce peak VRAM usage
        # Components not actively used are moved to CPU
        pipeline.enable_model_cpu_offload()
        return pipeline

    @staticmethod
    def pip_FLUX1_dev():
        """
        Initialize FLUX.1-dev model.
        
        Model: FLUX.1-dev (Fast, high-quality image generation)
        Pipeline: FluxPipeline
        Reference: https://huggingface.co/black-forest-labs/FLUX.1-dev
        
        FLUX.1-dev is optimized for fast inference with excellent quality,
        requiring fewer inference steps than diffusion-based models.
        
        Returns:
            FluxPipeline: Initialized pipeline ready for inference
        """
        from diffusers import FluxPipeline
        
        pipe = FluxPipeline.from_pretrained(
            "black-forest-labs/FLUX.1-dev",
            torch_dtype=torch.bfloat16,
            token=hf_token
        )
        
        # Place pipeline on CUDA device
        pipe.to("cuda")
        return pipe

    @staticmethod
    def pip_FLUX1_Krea_dev():
        """
        Initialize FLUX.1-Krea-dev model (Krea variant).
        
        Model: FLUX.1-Krea-dev (Specialized creative generation)
        Pipeline: FluxPipeline
        Reference: https://huggingface.co/black-forest-labs/FLUX.1-Krea-dev
        
        Returns:
            FluxPipeline: Initialized pipeline for creative image generation
        """
        from diffusers import FluxPipeline
        
        pipe = FluxPipeline.from_pretrained(
            "black-forest-labs/FLUX.1-Krea-dev",
            torch_dtype=torch.bfloat16,
            token=hf_token
        )
        
        pipe.to("cuda")
        return pipe

    @staticmethod
    def pip_z_image():
        """
        Initialize Z-Image-Turbo model.
        
        Model: Z-Image-Turbo (Fast image generation)
        Pipeline: ZImagePipeline
        Reference: https://huggingface.co/Tongyi-MAI/Z-Image-Turbo
        
        Returns:
            ZImagePipeline: Initialized high-speed inference pipeline
        """
        from diffusers import ZImagePipeline
        
        pipe = ZImagePipeline.from_pretrained(
            "Tongyi-MAI/Z-Image-Turbo",
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=False,
            token=hf_token
        )
        
        pipe.to("cuda")
        return pipe

    @staticmethod
    def pip_qwen_image():
        """
        Initialize Qwen-Image model from Alibaba.
        
        Model: Qwen-Image (Text-to-image from Alibaba's Qwen team)
        Pipeline: DiffusionPipeline
        Reference: https://huggingface.co/Qwen/Qwen-Image
        
        Returns:
            DiffusionPipeline: Generic diffusion pipeline for Qwen-Image
        """
        from diffusers import DiffusionPipeline
        
        model_name = "Qwen/Qwen-Image"
        
        # Adaptively select data type based on GPU availability
        torch_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        device = "cuda" if torch.cuda.is_available() else "cpu"

        pipe = DiffusionPipeline.from_pretrained(
            model_name, 
            torch_dtype=torch_dtype, 
            token=hf_token
        )
        
        pipe = pipe.to(device)
        return pipe

    @staticmethod
    def pip_qwen_image_2512():
        """
        Initialize Qwen-Image-2512 model (variant with 2512 resolution support).
        
        Model: Qwen-Image-2512 (Extended resolution variant)
        Pipeline: DiffusionPipeline
        Reference: https://huggingface.co/Qwen/Qwen-Image-2512
        
        Returns:
            DiffusionPipeline: Pipeline supporting higher resolution generation
        """
        from diffusers import DiffusionPipeline
        
        model_name = "Qwen/Qwen-Image-2512"

        # Select appropriate dtype and device
        torch_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        device = "cuda" if torch.cuda.is_available() else "cpu"

        pipe = DiffusionPipeline.from_pretrained(
            model_name, 
            torch_dtype=torch_dtype, 
            token=hf_token
        ).to(device)
        
        return pipe

    @staticmethod
    def pip_Hunyuan_image_2_1():
        """
        Initialize HunyuanImage-2.1 model from Tencent.
        
        Model: HunyuanImage-2.1 (Advanced image generation)
        Pipeline: HunyuanImagePipeline
        Reference: https://huggingface.co/tencent/HunyuanImage-2.1
        
        Note: Requires the hyimage library. Install with:
        #Clone the repository:
        git clone https://github.com/Tencent-Hunyuan/HunyuanImage-2.1.git
        mv HunyuanImage-2.1 HunyuanImage && cd HunyuanImage

        #Install dependencies:
        pip install -r requirements.txt
        pip install flash-attn==2.7.3 --no-build-isolation

        #Make sure you have installed the huggingface CLI and modelscope CLI.
        pip install -U "huggingface_hub[cli]"
        pip install modelscope

        
        #Download the pretrained DiT and VAE checkpoints:
        hf download tencent/HunyuanImage-2.1 --local-dir ./ckpts

        #MLLM
        hf download Qwen/Qwen2.5-VL-7B-Instruct --local-dir ./ckpts/text_encoder/llm

        #ByT5 encoder
        hf download google/byt5-small --local-dir ./ckpts/text_encoder/byt5-small
        modelscope download --model AI-ModelScope/Glyph-SDXL-v2 --local_dir ./ckpts/text_encoder/Glyph-SDXL-v2

        
        Returns:
            HunyuanImagePipeline: Initialized pipeline with FP8 quantization
        """
        from hyimage.diffusion.pipelines.hunyuanimage_pipeline import HunyuanImagePipeline
        
        # Supported variants: 'hunyuanimage-v2.1', 'hunyuanimage-v2.1-distilled'
        model_name = "hunyuanimage-v2.1"
        
        # Use FP8 quantization for memory efficiency
        pipe = HunyuanImagePipeline.from_pretrained(
            model_name=model_name, 
            use_fp8=True
        )
        
        pipe = pipe.to("cuda")
        return pipe


# =============================================================================
# MODEL REGISTRY DICTIONARY
# =============================================================================
# Central registry mapping user-friendly model names to their configurations.
# Each entry contains:
# - "id": Hugging Face model identifier
# - "pipe_fun": Reference to the factory method that initializes the pipeline

MODEL_CONFIG = {
    "FLUX.1-dev": {
        "id": "black-forest-labs/FLUX.1-dev",
        "pipe_fun": ModelConfig.pip_FLUX1_dev,
    },
    "FLUX.1-Krea-dev": {
        "id": "black-forest-labs/FLUX.1-Krea-dev",
        "pipe_fun": ModelConfig.pip_FLUX1_Krea_dev,
    },
    "Stable Diffusion 3.5 Large": {
        "id": "stabilityai/stable-diffusion-3.5-large",
        "pipe_fun": ModelConfig.pip_SD3_5,
    },
    "HunyuanImage-2.1": {
        "id": "tencent/HunyuanImage-2.1",
        "pipe_fun": ModelConfig.pip_Hunyuan_image_2_1, 
    },
    "Z-Image-Turbo": {
        "id": "Tongyi-MAI/Z-Image-Turbo",
        "pipe_fun": ModelConfig.pip_z_image, 
    },
    "Fibo-lite": {
        "id": "briaai/Fibo-lite",
        "pipe_fun": ModelConfig.pip_fibo, 
    },
    "Qwen-Image": {
        "id": "Qwen/Qwen-Image",
        "pipe_fun": ModelConfig.pip_qwen_image, 
    },
    "Qwen-Image-2512": {
        "id": "Qwen/Qwen-Image-2512",
        "pipe_fun": ModelConfig.pip_qwen_image_2512, 
    }
}
