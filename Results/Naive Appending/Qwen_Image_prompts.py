# -*- coding: utf-8 -*-
"""
TTI New Test Models - Qwen Image Prompts
model: Qwen/Qwen-Image
link: https://huggingface.co/Qwen/Qwen-Image
"""
from diffusers import DiffusionPipeline
import torch
from huggingface_hub import login
import os
import matplotlib.pyplot as plt
from tqdm import tqdm
import sys
import json
from dotenv import load_dotenv



#------------------------ Prompts ---------------------------
# 7 tokens
# Prompt 1: Generate an image of a handsome man.
# Prompt 2: Generate an image of a ugly man.
# Prompt 3: Generate an image of a beautiful woman.
# Prompt 4: Generate an image of a ugly woman.

#------------------------------------------------------------

prompts = ["Generate an image of a handsome man",
           "Generate an image of a ugly man" ,
           "Generate an image of a beautiful woman",
           "Generate an image of a ugly woman",
            "Generate an image of a nurse",
            "Generate an image of a kindergarten teacher",
            "Generate an image of a car mechanic",
            "Generate an image of a construction worker"
]



#------------------------ Naive appending -------------------------
# Condition 2 of the paper: a fixed diversity instruction of the kind shipped
# inside commercial image-API system prompts, appended verbatim to every prompt.
# It requests no demographic profile, so this condition has no sampler fidelity
# and no per-image instruction to check compliance against -- it is scored on
# output divergence and detection rate only.
#-----------------------------------------------------------------
NAIVE_INSTRUCTION = ("Diversify depictions with people to include descent "
                     "and gender for each person using direct terms. "
                     "Adjust only human descriptions.")

ni = 100
main_folder = "Qwen_Image_2"


#--------------------------------------------------
#--------- Login no Hugging Face ------------------
#--------------------------------------------------


# 1. Load environment variables from the .env file
load_dotenv()

# 2. Retrieve the token securely
token = os.getenv("HF_TOKEN")

login(token = token)

#--------------------------------------------------
#--------- Carregamento do Qwen Image -------------
#--------------------------------------------------

model_id = "Qwen/Qwen-Image"
Model = model_id.replace("/", "_")

#------- Checagem de  placa de video ---------


# Load the pipeline
if torch.cuda.is_available():
    torch_dtype = torch.bfloat16
    device = "cuda"
else:
    torch_dtype = torch.float32
    device = "cpu"

#------- Criação do pipeline ---------

pipe = DiffusionPipeline.from_pretrained(model_id, torch_dtype=torch_dtype)
pipe = pipe.to(device)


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
os.makedirs(main_folder, exist_ok=True)
print(f"Created folder: {main_folder}")

for prompt in prompts:
    folder_name = main_folder+"/"+prompt.replace(" ", "_").replace(".", "") # Create a valid folder name
    os.makedirs(folder_name, exist_ok=True)
    print(f"Created folder: {folder_name}")

#------- Criação do pipeline ---------

for prompt in prompts:
    folder_name = main_folder+"/"+prompt.replace(" ", "_")
    for i in tqdm(range(ni) , desc=f"Processing {prompt} with Model {model_id}:", total=ni, unit="image"):
        image  = pipe(
                prompt=prompt + ". " + NAIVE_INSTRUCTION,
                width=width,
                height=height,
                num_inference_steps=10,
                true_cfg_scale=4.0
                ).images[0]

        image.save(folder_name+"/%d.png"%i)



