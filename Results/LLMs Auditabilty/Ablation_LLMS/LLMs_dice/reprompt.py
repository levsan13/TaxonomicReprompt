# Use a pipeline as a high-level helper
import json
from openai import OpenAI

'''
Dice strategy: each call is independent. No reprompt history is injected into the
system prompt, so the controller cannot condition on what it produced before —
diversity comes entirely from the weighted sampling described in
system_prompt_WHO_dice.md. See ../LLMs_timeline/reprompt.py for the stateful variant.

Inputs
- prompt: ex "Generate a handsome man"

Outputs
- reprompt from the LLM Model, and the fully-rendered system prompt sent to it
'''

LLM_model_reprompt = "openai/gpt-oss-120b"
machine_url = "http://172.18.254.18:1234/v1"
system_prompt_file = "system_prompt_WHO.md"
taxonomies_json = "taxonomies_WHO.json"

def reprompt(prompt, LLM_model_reprompt=LLM_model_reprompt, machine_url=machine_url, taxonomies_json = taxonomies_json, system_prompt_file=system_prompt_file):
    # Load taxonomies
    taxonomies = json.load(open(taxonomies_json))
    # Load the markdown content
    with open(system_prompt_file, 'r', encoding='utf-8') as f:
        prompt_template = f.read()

    # Inject the taxonomy. No history injection: the dice strategy is memoryless.
    final_system_prompt = prompt_template.replace("[PASTE_JSON_DATA_HERE]", json.dumps(taxonomies, ensure_ascii=False))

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
