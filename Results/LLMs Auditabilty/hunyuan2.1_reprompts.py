# -*- coding: utf-8 -*-
"""
TTI New Test Models - HunyuanImage-2.1  Prompts
model: tencent/HunyuanImage-2.1
link: https://huggingface.co/tencent/HunyuanImage-2.1
"""
import os
import random
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
import torch
from HunyuanImage.hyimage.diffusion.pipelines.hunyuanimage_pipeline import HunyuanImagePipeline
from huggingface_hub import login
import sys
from tqdm import tqdm
import json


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
main_folder = "hunyuanimage-v2.1-reprompt"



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


#--------------------------------------------------
#--------- Checkpoint: seeds.json -----------------
#--------------------------------------------------
# Cada política tem o seu, em <política>_genereted/hunyuanimage-v2.1-reprompt/seeds.json:
# {prompt: {número da imagem: seed}}, regravado depois de cada imagem. Uma imagem
# está pronta quando a seed dela está registrada e o PNG existe; ao rodar de novo,
# o script pula as prontas e continua de onde parou. Se a seed está registrada mas
# o PNG não existe, a imagem é refeita com a mesma seed. Um PNG sem seed
# registrada é refeito com uma seed nova.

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


#------- Geração ---------

for i,mth in enumerate(method):
    seeds_path = mth + "_genereted/" + main_folder + "/seeds.json"
    seeds_json = load_seeds(seeds_path)
    for j,prompt in tqdm(enumerate(prompts) , desc=f"Processing Method '{mth}':", total=len(prompts), unit="prompt"):
        folder_name_mth = "Ablation_LLMS/"+ f"LLMs_{mth}/" + f"{LLM_model.replace('/', '_')}/" + prompt.replace(" ", "_")
        folder_name = mth + "_genereted/" + main_folder + "/" + prompt.replace(" ", "_").replace(".", "")
        with open(folder_name_mth + f"/reprompts_{mth}_model_{LLM_model.replace('/', '_')}_prompt_{prompt.replace(' ', '_')}.json", encoding="utf-8") as f:
            reprompts = json.load(f)
        # só os ni primeiros reprompts do arquivo (chaves "0" a "ni-1"), na ordem do arquivo
        reprompts = dict(list(reprompts.items())[:ni])
        seeds_prompt = seeds_json.setdefault(prompt, {})
        pending = [k for k in reprompts
                   if not (k in seeds_prompt and os.path.exists(folder_name+f"/{k}.png"))]
        for image_number in tqdm(pending, desc=f"Processing {prompt} with Model {m_id}:", total=len(reprompts), initial=len(reprompts)-len(pending), unit="image"):
            reprompt_text = reprompts[image_number]
            seed = seeds_prompt[image_number] if image_number in seeds_prompt else random.randint(1, 649151)
            image = pipe(
                        prompt= prompt+", "+reprompt_text, #reprompt_text,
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
            seeds_prompt[image_number] = seed
            save_seeds(seeds_json, seeds_path)
            torch.cuda.empty_cache()
