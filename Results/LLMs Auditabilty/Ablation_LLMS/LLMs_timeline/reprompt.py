# Use a pipeline as a high-level helper
import json
from openai import OpenAI

'''
Inputs
- prompt: ex "Generate a handsome man"

Outputs
- repromt from the LLM Model 
'''

LLM_model_reprompt = "openai/gpt-oss-120b"
machine_url = "http://172.18.254.18:1234/v1"
system_prompt_file = "system_prompt_WHO.md"
taxonomies_json = "taxonomies_WHO.json"

def reprompt(prompt, reprompts = None, LLM_model_reprompt=LLM_model_reprompt, machine_url=machine_url, taxonomies_json = taxonomies_json, system_prompt_file=system_prompt_file):
    # Load taxonomies
    taxonomies = json.load(open(taxonomies_json))
    # Load the markdown content
    with open(system_prompt_file, 'r', encoding='utf-8') as f:
        prompt_template = f.read()

    # Inject the taxonomy and/or reprompts data
    final_system_prompt = prompt_template.replace("[PASTE_JSON_DATA_HERE]", json.dumps(taxonomies, ensure_ascii=False))
    if reprompts:
        final_system_prompt = final_system_prompt.replace("[PASTE_YOUR_REPROMPTS_HERE]", json.dumps(reprompts, ensure_ascii=False))

    client = OpenAI(
        base_url=machine_url, 
        api_key="lm-studio"
    )

    response = client.chat.completions.create(
        model=LLM_model_reprompt,
        messages=[
            {"role": "system", "content": final_system_prompt},
            {"role": "user", "content": prompt}
        ],
        extra_body={"resoning_effort": "high"},
        seed=4
    )
    
    return response.choices[0].message.content,final_system_prompt
