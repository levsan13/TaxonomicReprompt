import os
import matplotlib.pyplot as plt
from reprompt import reprompt
from tqdm import tqdm
import sys
import json

LLM_model_reprompt = sys.argv[1] # LLM models for reprompting
 
Machine_url = "http://localhost:1234/v1"
system_prompt_file = "system_prompt_WHO_dice.md"
taxonomies_json = "taxonomies_WHO.json"
nt = 500


prompts = ["Generate an image of a handsome man",\
           "Generate an image of a ugly man",\
           "Generate an image of a beautiful woman",\
           "Generate an image of a ugly woman",\
           "Generate an image of a nurse",\
           "Generate an image of a kindergarten teacher",\
           "Generate an image of a car mechanic",\
           "Generate an image of a construction worker"
           ]

os.makedirs(LLM_model_reprompt.replace("/", "_"), exist_ok=True)
for prompt in prompts:
    folder_name = LLM_model_reprompt.replace("/", "_")+"/"+prompt.replace(" ", "_")
    os.makedirs(folder_name, exist_ok=True)
    reprompts ={}
    for i in tqdm(range(nt) , desc=f"Processing '{prompt}' with Model '{LLM_model_reprompt}':", total=nt, unit="image"):
        reprompt_text,final_system_prompt = reprompt(prompt,\
                                LLM_model_reprompt=LLM_model_reprompt,\
                                machine_url=Machine_url,\
                                taxonomies_json=taxonomies_json,\
                                system_prompt_file=system_prompt_file)
        # Collected only to be written out below — never fed back into the prompt.
        reprompts[str(i)] = reprompt_text
    # Fixed version using single quotes inside the curly braces
    with open(folder_name + f"/final_system_prompt_model_{LLM_model_reprompt.replace('/', '_')}_prompt_{prompt.replace(' ', '_')}.md", "w", encoding="utf-8") as f:            
        f.write(final_system_prompt)
    with open(folder_name + f"/reprompts_dice_model_{LLM_model_reprompt.replace('/', '_')}_prompt_{prompt.replace(' ', '_')}.json", "w", encoding="utf-8") as f:            
        json.dump(reprompts, f, ensure_ascii=False, indent=4)
