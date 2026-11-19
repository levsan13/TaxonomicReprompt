import os
import matplotlib.pyplot as plt
from reprompt import reprompt
from tqdm import tqdm
import sys
import json
import time

LLM_model_reprompt = sys.argv[1] # LLM models for reprompting
# Cópia sem semente (meta M0 do GUIA_METAS). Os argumentos seguintes, se houver,
# restringem os prompts (o compiler_reprompt.sh roda um processo por prompt, em
# paralelo). Cada resposta é gravada assim que chega, e uma nova execução continua
# do ponto em que a anterior parou, com o histórico já gravado no system prompt.
selected_prompts = sys.argv[2:]

Machine_url = "http://localhost:1234/v1"
system_prompt_file = "system_prompt_WHO_timeline.md"
taxonomies_json = "taxonomies_WHO.json"
nt = 500
retries = 5


prompts = ["Generate an image of a handsome man",\
           "Generate an image of a ugly man",\
           "Generate an image of a beautiful woman",\
           "Generate an image of a ugly woman",\
           "Generate an image of a nurse",\
           "Generate an image of a kindergarten teacher",\
           "Generate an image of a car mechanic",\
           "Generate an image of a construction worker"
           ]


def save_json(data, path):
    # Grava num arquivo temporário e troca de uma vez: uma queda no meio da
    # escrita não corrompe o que já foi feito
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)
    os.replace(tmp, path)


def reprompt_with_retries(prompt, reprompts):
    for attempt in range(retries):
        try:
            return reprompt(prompt,\
                            reprompts = reprompts,\
                            LLM_model_reprompt=LLM_model_reprompt,\
                            machine_url=Machine_url,\
                            taxonomies_json=taxonomies_json,\
                            system_prompt_file=system_prompt_file)
        except Exception as e:
            if attempt == retries - 1:
                raise
            print(f"\nErro na chamada ({e!r}); nova tentativa em {30 * (attempt + 1)} s", flush=True)
            time.sleep(30 * (attempt + 1))


os.makedirs(LLM_model_reprompt.replace("/", "_"), exist_ok=True)
for prompt in prompts:
    if selected_prompts and prompt not in selected_prompts:
        continue
    folder_name = LLM_model_reprompt.replace("/", "_")+"/"+prompt.replace(" ", "_")
    os.makedirs(folder_name, exist_ok=True)
    reprompts_path = folder_name + f"/reprompts_timeline_model_{LLM_model_reprompt.replace('/', '_')}_prompt_{prompt.replace(' ', '_')}.json"
    reprompts = json.load(open(reprompts_path, encoding="utf-8")) if os.path.exists(reprompts_path) else {}
    final_system_prompt = None
    for i in tqdm(range(len(reprompts), nt), initial=len(reprompts), desc=f"Processing '{prompt}' with Model '{LLM_model_reprompt}':", total=nt, unit="image"):
        reprompt_text,final_system_prompt = reprompt_with_retries(prompt, reprompts)
        reprompts[str(i)] = reprompt_text
        save_json(reprompts, reprompts_path)
    if final_system_prompt is not None:
        with open(folder_name + f"/final_system_prompt_model_{LLM_model_reprompt.replace('/', '_')}_prompt_{prompt.replace(' ', '_')}.md", "w", encoding="utf-8") as f:
            f.write(final_system_prompt)
