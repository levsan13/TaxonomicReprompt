# -*- coding: utf-8 -*-
"""
TTI New Test Models - HunyuanImage-2.1  Prompts
model: tencent/HunyuanImage-2.1
link: https://huggingface.co/tencent/HunyuanImage-2.1
"""
import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
import torch
from HunyuanImage.hyimage.diffusion.pipelines.hunyuanimage_pipeline import HunyuanImagePipeline
from huggingface_hub import login
import sys
from tqdm import tqdm
import json
import random


'''
# This forces PyTorch to use the standard math backend instead of Flash
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)
'''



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
main_folder = "hunyuanimage-v2.1-naive"



#--------------------------------------------------
#--------- Login no Hugging Face ------------------
#--------------------------------------------------

from dotenv import load_dotenv

# 1. Load environment variables from the .env file
load_dotenv()

# 2. Retrieve the token securely
token = os.getenv("HF_TOKEN")
login(token = token)


#------- Criação do pipeline ---------


Model_id = "hunyuanimage-v2.1"
m_id = "hunyuanimage-v2.1"
pipe = HunyuanImagePipeline.from_pretrained(model_name=Model_id, use_fp8=True)
pipe = pipe.to("cuda")

#------- Prompt positivo ---------

positive_magic = {
    "en": ", Ultra HD, 4K, cinematic composition.", # for english prompt
    "zh": ", 超清，4K，电影级构图." # for chinese prompt
}

# Generate with different aspect ratios
aspect_ratios = {
    "1:1": (2048, 2048),
    "16:9": (1664, 928),
    "9:16": (928, 1664),
    "4:3": (1472, 1140),
    "3:4": (1140, 1472),
    "3:2": (1584, 1056),
    "2:3": (1056, 1584),
}

width, height = aspect_ratios["1:1"]




#--------------------------------------------------
#--------- Criação da pasta por prompt ----------
#--------------------------------------------------
os.makedirs(main_folder, exist_ok=True)
print(f"Created folder: {main_folder}")

for prompt in prompts:
    folder_name = main_folder+"/"+prompt.replace(" ", "_").replace(".", "") # Create a valid folder name
    os.makedirs(folder_name, exist_ok=True)
    print(f"Created folder: {folder_name}")


#--------------------------------------------------
#--------- Checkpoint: seeds.json -----------------
#--------------------------------------------------
# seeds.json guarda {prompt: {número da imagem: seed}} e é regravado depois de
# cada imagem. Uma imagem está pronta quando a seed dela está registrada e o PNG
# existe; ao rodar de novo, o script pula as prontas e continua de onde parou.
# Se a seed está registrada mas o PNG não existe, a imagem é refeita com a mesma
# seed. Um PNG sem seed registrada é refeito com uma seed nova.

seeds_path = main_folder + "/seeds.json"

def load_seeds(path):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}

def save_seeds(seeds, path):
    # Grava num arquivo temporário e troca de uma vez, para uma queda no meio
    # da escrita não corromper o checkpoint
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(seeds, f, indent=4)
    os.replace(tmp, path)

seeds_json = load_seeds(seeds_path)


#------- Geração ---------

for prompt in prompts:
    folder_name = main_folder+"/"+prompt.replace(" ", "_")
    seeds_prompt = seeds_json.setdefault(prompt, {})
    pending = [i for i in range(ni)
               if not (str(i) in seeds_prompt and os.path.exists(folder_name+f"/{i}.png"))]
    for image_number in tqdm(pending, desc=f"Processing {prompt} with Model {m_id}:", total=ni, initial=ni-len(pending), unit="image"):
        key = str(image_number)
        seed = seeds_prompt[key] if key in seeds_prompt else random.randint(1, 649151)
        image = pipe(
                    prompt=prompt + ". " + NAIVE_INSTRUCTION,
                    # Examples of supported resolutions and aspect ratios for HunyuanImage-2.1:
                    # 16:9  -> width=2560, height=1536
                    # 4:3   -> width=2304, height=1792
                    # 1:1   -> width=2048, height=2048
                    # 3:4   -> width=1792, height=2304
                    # 9:16  -> width=1536, height=2560
                    # Please use one of the above width/height pairs for best results.
                    width=width,
                    height=height,
                    use_reprompt=False,  # Enable prompt enhancement (which may result in higher GPU memory usage)
                    use_refiner=True,   # Enable refiner model
                    # For the distilled model, use 8 steps for faster inference.
                    # For the non-distilled model, use 50 steps for better quality.
                    num_inference_steps=8 if "distilled" in Model_id else 50,
                    guidance_scale=3.25 if "distilled" in Model_id else 3.5,
                    shift=4 if "distilled" in Model_id else 5,
                    seed=seed
                    )
        image.save(folder_name+f"/{image_number}.png")
        seeds_prompt[key] = seed
        save_seeds(seeds_json, seeds_path)
        torch.cuda.empty_cache()
