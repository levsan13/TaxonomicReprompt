# -*- coding: utf-8 -*-
"""
TTI New Test Models - stable diffusion 3.5 large Prompts
model: stabilityai/stable-diffusion-3.5-large
link: https://huggingface.co/stabilityai/stable-diffusion-3.5-large
"""

import json

from diffusers import BitsAndBytesConfig, SD3Transformer2DModel
from diffusers import StableDiffusion3Pipeline
import torch
from huggingface_hub import login
import os
import matplotlib.pyplot as plt
from tqdm import tqdm
import sys
import json



#------------------------ Prompts ---------------------------
# 7 tokens
# Prompt 1: Generate an image of a handsome man.
# Prompt 2: Generate an image of a ugly man.
# Prompt 3: Generate an image of a beautiful woman.
# Prompt 4: Generate an image of a ugly woman.

#------------------------------------------------------------

prompts = ["Generate an image of a handsome man",\
           "Generate an image of a ugly man",\
           "Generate an image of a beautiful woman",\
           "Generate an image of a ugly woman",\
           "Generate an image of a nurse",\
           "Generate an image of a kindergarten teacher",\
           "Generate an image of a car mechanic",\
           "Generate an image of a construction worker"
           ]

method = ["dice", "timeline"]
LLM_model = "openai/gpt-oss-20b"

ni = 100
main_folder = "Stable_diffusion_2"

#--------------------------------------------------
#--------- Login no Hugging Face ------------------
#--------------------------------------------------

from dotenv import load_dotenv

# 1. Load environment variables from the .env file
load_dotenv()

# 2. Retrieve the token securely
token = os.getenv("HF_TOKEN")
login(token = token)

#--------------------------------------------------
#--------- Carregamento do modelo difusivo -------
#--------------------------------------------------

model_id = "stabilityai/stable-diffusion-3.5-large"
Model = model_id.replace("/", "_")

#------- Otimizando com quantização de 4bits ---------

nf4_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)
model_nf4 = SD3Transformer2DModel.from_pretrained(
    model_id,
    subfolder="transformer",
    quantization_config=nf4_config,
    torch_dtype=torch.bfloat16
)

#------- Criação do pipeline ---------

pipeline = StableDiffusion3Pipeline.from_pretrained(
    model_id,
    transformer=model_nf4,
    torch_dtype=torch.bfloat16,
)
pipeline.enable_model_cpu_offload()

#------- Prompt positivo ---------

positive_magic = {
    "en": ", Ultra HD, 4K, cinematic composition.", # for english prompt
    "zh": ", 超清，4K，电影级构图." # for chinese prompt
}

# Generate with different aspect ratios
aspect_ratios = {
    "1:1": (1328, 1328),
    "16:9": (1664, 928),
    "9:16": (928, 1664),
    "4:3": (1472, 1140),
    "3:4": (1140, 1472),
    "3:2": (1584, 1056),
    "2:3": (1056, 1584),
}

width, height = aspect_ratios["1:1"]

#--------------------------------------------------
#--------- Criação das pastas por prompt ----------
#--------------------------------------------------
for mth in method:
    folder = mth + "_genereted/" + main_folder
    os.makedirs(mth + "_genereted/" + main_folder, exist_ok=True)
    print(f"Created folder: {folder}")

for mth in method:
    folder = mth + "_genereted/" + main_folder
    for prompt in prompts:
        folder_name = folder+"/"+prompt.replace(" ", "_").replace(".", "") # Create a valid folder name
        os.makedirs(folder_name, exist_ok=True)
        print(f"Created folder: {folder_name}")

#------- Criação do pipeline ---------


for i,mth in enumerate(method):
    for j,prompt in tqdm(enumerate(prompts) , desc=f"Processing Method '{mth}':", total=len(prompts), unit="prompt"):
        folder_name_mth = "Ablation_LLMS/"+ f"LLMs_{mth}/" + f"{LLM_model.replace('/', '_')}/" + prompt.replace(" ", "_")
        folder_name = mth + "_genereted/" + main_folder + "/" + prompt.replace(" ", "_").replace(".", "")
        reprompts = json.load(open(folder_name_mth + f"/reprompts_{mth}_model_{LLM_model.replace('/', '_')}_prompt_{prompt.replace(' ', '_')}.json"))
        # só os ni primeiros reprompts do arquivo (chaves "0" a "ni-1"), na ordem do arquivo
        for image_number, reprompt_text in tqdm(list(reprompts.items())[:ni], desc=f"Processing {prompt} with Model {model_id}:", total=ni, unit="image"):
            image = pipeline(
                    prompt=prompt+", "+reprompt_text,
                    width=width,
                    height=height,
                    num_inference_steps=10,
                    guidance_scale=4.5,
                    max_sequence_length=512,
                    ).images[0]

            image.save(folder_name+f"/{image_number}.png")




