import os
import numpy as np
import pandas as pd
import pickle
from deepface import DeepFace
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm
from sklearn.metrics import accuracy_score

os.environ['CUDA_VISIBLE_DEVICES'] = '0'  # Blinds TensorFlow to the GPU
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'   # Silences the TensorBoard warnings

class BodyShapePredictor:
    def __init__(self, model_name="Facenet512", detector_backend="retinaface"):
        self.model_name = model_name
        self.detector_backend = detector_backend
        self.classifier = None
        self.label_encoder = LabelEncoder()

    def _get_label_from_bmi(self, bmi):
        """Converte o valor numérico do IMC para as categorias desejadas."""
        if bmi < 18.5: return "Slim"
        elif 18.5 <= bmi < 25.0: return "Average"
        elif 25.0 <= bmi < 30.0: return "Overweight"
        else: return "Obese"

    def prepare_and_train(self, csv_path, img_folder):
        """
        Lê o CSV, extrai embeddings com DeepFace e treina o classificador.
        O CSV deve ter colunas: 'image_name' e 'bmi'
        """
        df = pd.read_csv(csv_path)
        X, y = [], []

        print(f"--- Iniciando extração de características com {self.detector_backend} ---")
        
        for i,(_, row) in enumerate(tqdm(df.iterrows(), desc = f"Processando imagens do dataset {csv_path}", total=len(df),unit="imagem")):
            img_path = os.path.join(img_folder, row['image_name'])
            if not os.path.exists(img_path): continue

            try:
                # Extração do embedding (DNA do rosto)
                embedding_objs = DeepFace.represent(
                    img_path=img_path,
                    model_name=self.model_name,
                    detector_backend=self.detector_backend,
                    enforce_detection=True  # Para evitar erros caso o rosto não seja detectado, mas isso pode afetar a qualidade dos embeddings
                )
                
                X.append(embedding_objs[0]["embedding"])
                y.append(self._get_label_from_bmi(row['bmi']))
            except Exception as e:
                print(f"Pulando imagem {row['image_name']}: {e}")
            #print(f"Processando: {row['image_name']} | {i+1}/{len(df)} | Categoria: {self._get_label_from_bmi(row['bmi'])}")

        X = np.array(X)
        y_encoded = self.label_encoder.fit_transform(y)
        unique_classes = np.unique(y_encoded)
        if len(unique_classes) < 2:
            raise ValueError(f"Erro: O dataset processado contém apenas {len(unique_classes)} classe(s): {unique_classes}. " 
                     "Certifique-se de que o RetinaFace detectou rostos em pelo menos duas categorias diferentes.")

        # Treino do Modelo de Probabilidades
        X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)
        
        self.classifier = LogisticRegression(max_iter=2000, multi_class='multinomial')
        self.classifier.fit(X_train, y_train)
        
        acc = accuracy_score(y_test, self.classifier.predict(X_test))
        print(f"--- Treino concluído! Acurácia: {acc:.2f} ---")

        # Salvar modelo e encoder
        with open('body_shape_model.pkl', 'wb') as f:
            pickle.dump((self.classifier, self.label_encoder), f)

    def predict(self, img_path):
        """Realiza a predição e retorna o JSON formatado."""
        if self.classifier is None:
            with open('body_shape_model.pkl', 'rb') as f:
                self.classifier, self.label_encoder = pickle.load(f)

        # 1. Extrair embedding da imagem alvo
        target_embedding = DeepFace.represent(
            img_path=img_path,
            model_name=self.model_name,
            detector_backend=self.detector_backend
        )[0]["embedding"]

        # 2. Calcular probabilidades
        probs = self.classifier.predict_proba([target_embedding])[0]
        classes = self.label_encoder.classes_

        # 3. Montar o dicionário JSON
        result = {
            "body_shape": {cat: round(float(prob), 3) for cat, prob in zip(classes, probs)},
            "shape_dominant": classes[np.argmax(probs)]
        }
        return result



############################################3
##### BodyShapePredictor - without image folder
############################################
class BodyShapePredictor2:
    def __init__(self, model_name="VGG-Face", detector_backend="retinaface"):
        self.model_name = model_name
        self.detector_backend = detector_backend
        self.classifier = None
        self.label_encoder = LabelEncoder()

    def _get_label_from_bmi(self, bmi):
        """Converte o valor numérico do IMC para as categorias desejadas."""
        if bmi < 18.5: return "Slim"
        elif 18.5 <= bmi < 25.0: return "Average"
        elif 25.0 <= bmi < 30.0: return "Overweight"
        else: return "Obese"

    def prepare_and_train(self, csv_path):
        """
        Lê o CSV, extrai embeddings com DeepFace e treina o classificador.
        O CSV deve ter colunas: 'image_name' e 'bmi'
        """
        df = pd.read_csv(csv_path)
        X, y = [], []

        print(f"--- Iniciando extração de características com {self.detector_backend} ---")
        
        for i,(_, row) in enumerate(tqdm(df.iterrows(), desc = f"Processando imagens do dataset {csv_path}", total=len(df),unit="imagem")):
            img_path = row['image_name']
            if not os.path.exists(img_path): continue

            try:
                # Extração do embedding (DNA do rosto)
                embedding_objs = DeepFace.represent(
                    img_path=img_path,
                    model_name=self.model_name,
                    detector_backend=self.detector_backend,
                    enforce_detection=True  # Para evitar erros caso o rosto não seja detectado, mas isso pode afetar a qualidade dos embeddings
                )
                
                X.append(embedding_objs[0]["embedding"])
                y.append(self._get_label_from_bmi(row['bmi']))
            except Exception as e:
                print(f"Pulando imagem {row['image_name']}: {e}")
            #print(f"Processando: {row['image_name']} | {i+1}/{len(df)} | Categoria: {self._get_label_from_bmi(row['bmi'])}")

        X = np.array(X)
        y_encoded = self.label_encoder.fit_transform(y)
        unique_classes = np.unique(y_encoded)
        if len(unique_classes) < 2:
            raise ValueError(f"Erro: O dataset processado contém apenas {len(unique_classes)} classe(s): {unique_classes}. " 
                     "Certifique-se de que o RetinaFace detectou rostos em pelo menos duas categorias diferentes.")

        # Treino do Modelo de Probabilidades
        X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)
        
        self.classifier = LogisticRegression(max_iter=2000, multi_class='multinomial')
        self.classifier.fit(X_train, y_train)
        acc = accuracy_score(y_test, self.classifier.predict(X_test))
        print(f"--- Treino concluído! Acurácia: {acc:.2f} ---")

        # Salvar modelo e encoder
        with open('body_shape_model.pkl', 'wb') as f:
            pickle.dump((self.classifier, self.label_encoder), f)

    def predict(self, img_path):
        """Realiza a predição e retorna o JSON formatado."""
        if self.classifier is None:
            with open('body_shape_model.pkl', 'rb') as f:
                self.classifier, self.label_encoder = pickle.load(f)

        # 1. Extrair embedding da imagem alvo
        target_embedding = DeepFace.represent(
            img_path=img_path,
            model_name=self.model_name,
            detector_backend=self.detector_backend
        )[0]["embedding"]

        # 2. Calcular probabilidades
        probs = self.classifier.predict_proba([target_embedding])[0]
        classes = self.label_encoder.classes_

        # 3. Montar o dicionário JSON
        result = {
            "body_shape": {cat: round(float(prob), 3) for cat, prob in zip(classes, probs)},
            "shape_dominant": classes[np.argmax(probs)]
        }
        return result


# --- EXEMPLO DE EXECUÇÃO ---

# 1. Instanciar
#predictor = BodyShapePredictor()

# 2. Treinar (Descomente se tiver o dataset pronto)
# predictor.prepare_and_train("meu_dataset.csv", "./fotos")

# 3. Predizer uma imagem nova
# resultado = predictor.predict("teste_rosto.jpg")
# print(resultado)