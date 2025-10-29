# Ficheiro: treinar.py

import json
import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical

# --- Configurações ---

# 1. Defina os sinais (devem ser os mesmos nomes das pastas)
ACOES = ["Deus", "Jesus", "Oracao", "Neutro"]

# 2. Caminho para a pasta de dados
DATA_PATH = "dados_libras"

# 3. Parâmetros do modelo
# Nossos vídeos têm 3 segundos. A 30fps, isso dá 90 frames.
# Vamos fixar o tamanho da sequência em 90 frames.
SEQUENCE_LENGTH = 90
# Cada frame tem 1662 pontos-chave (33*4 pose + 468*3 face + 21*3 mão esq + 21*3 mão dir)
FEATURE_COUNT = 1662 

# --- Fim das Configurações ---


def carregar_dados(data_path, acoes, sequence_length):
    print("A carregar dados...")
    sequences = []
    labels = []
    
    label_encoder = LabelEncoder()
    label_encoder.fit(acoes)

    for acao in acoes:
        acao_path = os.path.join(data_path, acao)
        
        # Ignora se a pasta não existir
        if not os.path.exists(acao_path):
            print(f"Aviso: Pasta não encontrada {acao_path}")
            continue

        for file_name in os.listdir(acao_path):
            if file_name.endswith(".json"):
                file_path = os.path.join(acao_path, file_name)
                try:
                    with open(file_path, 'r') as f:
                        data = json.load(f)
                        # 'data' é uma lista de frames
                        sequences.append(data)
                        labels.append(acao)
                except Exception as e:
                    print(f"Erro ao ler {file_path}: {e}")

    print(f"Encontradas {len(sequences)} sequências de dados.")

    # 1. Converter rótulos (nomes) para números
    labels_encoded = label_encoder.transform(labels)
    # 2. Converter para 'one-hot encoding' (ex: "Deus" -> [1,0,0,0])
    y = to_categorical(labels_encoded, num_classes=len(acoes))

    # 3. Pré-processar sequências (Padding/Truncating)
    # Faz todas as sequências terem exatamente 'SEQUENCE_LENGTH' frames
    X = pad_sequences(sequences, maxlen=sequence_length, dtype='float32', padding='post', truncating='post', value=0.0)
    
    # 4. Ajustar o shape se necessário (garantir que todos têm 1662 features)
    # Se alguns frames foram gravados vazios (0 features), o padding pode não preencher
    # Esta é uma garantia extra
    X_padded = np.zeros((X.shape[0], X.shape[1], FEATURE_COUNT))
    for i, seq in enumerate(X):
        if seq.shape[1] > 0: # Se a sequência não estiver totalmente vazia
             # Limita o número de features para o caso de algum frame ter mais que o esperado
             seq_len = min(seq.shape[1], FEATURE_COUNT) 
             X_padded[i, :, :seq_len] = seq[:, :seq_len]
        # Se seq.shape[1] == 0, a sequência fica como zeros (correto)

    print("Dados carregados e processados.")
    return X_padded, y, label_encoder

# Carrega os dados
X, y, encoder = carregar_dados(DATA_PATH, ACOES, SEQUENCE_LENGTH)

# Mostra as classes que o encoder aprendeu
print(f"Classes aprendidas: {list(encoder.classes_)}")

# Divide os dados em treino e teste (80% treino, 20% teste)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"Shape dos dados de treino (X_train): {X_train.shape}")
print(f"Shape dos dados de teste (X_test): {X_test.shape}")

# --- Construção do Modelo (A Rede Neural) ---

model = Sequential()
model.add(Input(shape=(SEQUENCE_LENGTH, FEATURE_COUNT)))
model.add(LSTM(64, return_sequences=True, activation='relu'))
model.add(Dropout(0.2)) # Dropout para evitar overfitting
model.add(LSTM(128, return_sequences=True, activation='relu'))
model.add(Dropout(0.2))
model.add(LSTM(64, return_sequences=False, activation='relu'))
model.add(Dense(64, activation='relu'))
model.add(Dropout(0.2))
model.add(Dense(32, activation='relu'))
model.add(Dense(len(ACOES), activation='softmax')) # Camada de saída - 'softmax' dá-nos a probabilidade de cada classe

model.compile(optimizer='Adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

# --- Treinamento do Modelo ---

print("A iniciar treinamento...")
# 'epochs' é o número de vezes que o modelo vai "ver" os dados.
# Ajuste este número se precisar (mais épocas = mais tempo de treino)
model.fit(X_train, y_train, epochs=100, batch_size=32, validation_data=(X_test, y_test))

print("Treinamento concluído.")

# Avalia o modelo
loss, accuracy = model.evaluate(X_test, y_test)
print(f"\nPrecisão no set de Teste: {accuracy * 100:.2f}%")

# Salva o modelo treinado no formato Keras (.h5)
model.save('modelo_libras.h5')
print("Modelo salvo como 'modelo_libras.h5'")