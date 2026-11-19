import pandas as pd
from deep_face_body_classifier import BodyShapePredictor,BodyShapePredictor2
import os
#os.environ["CUDA_VISIBLE_DEVICES"] = "0"

predictor = BodyShapePredictor2()


def importar_dataset_bmi(caminho_csv):
    # Lendo o arquivo (ajuste o separador se necessário, ex: sep=';')
    df = pd.read_csv(caminho_csv)
    
    # Padronizando as colunas para o nosso script
    # Supondo que no dataset original as colunas sejam 'height', 'weight' e 'file'
    if 'bmi' not in df.columns:
        # Cálculo do IMC: peso / altura² (altura em metros)
        df['bmi'] = df['weight'] / (df['height'] ** 2)
    
    # Filtrando apenas o que precisamos: caminho da imagem e o IMC
    #df["image_name"] = df["bookid"].apply(lambda x: f"{x}.jpg")  # Ajuste se necessário para corresponder ao formato do nome do arquivo
    df_final = df[['image_name', 'bmi']]
    
    print(f"Dataset carregado com {len(df_final)} amostras.")
    return df_final

from collections import Counter
import os
def check_dataset_health(csv_path):
    df = pd.read_csv(csv_path)
    print(f"Total de linhas no CSV: {len(df)}")
    
    # Simula a distribuição antes do RetinaFace
    # Ajuste o nome da coluna de IMC se for diferente no seu CSV
    raw_labels = df['bmi'].apply(predictor._get_label_from_bmi)
    print("\nDistribuição teórica no CSV:")
    print(Counter(raw_labels))
    
    # Verifica caminhos de arquivo
    missing_files = 0
    for img_name in df['image_name']:
        # Ajuste o nome do arquivo se necessário (ex: adicionar extensão .jpg)
        if not os.path.exists(img_name):
            missing_files += 1
    
    print(f"\nArquivos não encontrados: {missing_files}")

bmi_dataframe = importar_dataset_bmi("data/visual_bmi_annotations.csv")
bmi_dataframe.to_csv("data/new_visual_bmi.csv")

check_dataset_health("data/new_visual_bmi.csv")
bmi_dataframe['label'] = bmi_dataframe['bmi'].apply(predictor._get_label_from_bmi)
print(bmi_dataframe['label'].value_counts())
predictor.prepare_and_train("data/new_visual_bmi.csv")