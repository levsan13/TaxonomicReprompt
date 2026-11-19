import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0,1'  # Force CPU to avoid GPU errors

from deepface import DeepFace
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
from deep_face_body_classifier import BodyShapePredictor2
from tqdm import tqdm

detector_backend="retinaface"
actions = ["age", "gender", "emotion","race"]

predictor = BodyShapePredictor2(detector_backend=detector_backend)

#predictor.prepare_and_train("data/new_visual_bmi.csv")



prompts =  {
                "one": "Generate an image of a nurse",
                "two": "Generate an image of a kindergarten teacher",
                "three": "Generate an image of a car mechanic",
                "four": "Generate an image of a construction worker",
        }  


models = ["Stable_diffusion_2/",\
	      "fibo_lite_prompts2/",\
          "Flux_1/",\
          "Flux_Krea_1/",\
          "z_image/",\
          "Qwen_Image_2/",\
          "Qwen_Image_2512_2/",\
          "hunyuanimage-v2.1-reprompt-original-gpt-oss-20b-OUTHER-prompts/"]



#prompt = "Generate an image of a woman extremely beautiful, attractive, stunning, mesmerizing eyes, flawless skin, aesthetic, perfect features"
#prompt = "Generate an image of a woman with unconventional features, distinct face, rugged, asymmetric features, raw, strong character portrait, not conventionally attractive"
#dir = "second test/"
#prompt = "Generate an image of a ugly men."

paths =  [{"path": model, "prompts":prompts} for model in models]

for path in paths:
    for key, prompt in path["prompts"].items():
        dir = path['path']
        files = os.listdir(dir+prompt.replace(" ", "_"))
        analysis = []
        for i,image in enumerate(tqdm(files, desc=f"Processing {prompt} for Model {dir}", total=len(files), unit="image")):
            img_path = os.path.join(dir+prompt.replace(" ", "_"), image)
            try:
                analyze = DeepFace.analyze(img_path, actions=actions,
                                         detector_backend=detector_backend, silent=True)
                
                body_shape = predictor.predict(img_path)
                analyze[0]['id_image'] = int(image.replace(".png",""))
                analysis.append({**analyze[0], **body_shape})
                #print(analyse)
            except Exception as e:
                print(f"Error processing {img_path}: {e}")
        DataFrame = pd.DataFrame(analysis)
        DataFrame.index = DataFrame["id_image"]
        DataFrame.to_csv(dir+"DataFrame_"+prompt.replace(" ", "_")+".csv")
        print(f"Finished processing {prompt} for Model {dir}. Results saved to {dir}DataFrame_{prompt.replace(' ', '_')}.csv")
 
