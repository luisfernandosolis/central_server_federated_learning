"""
Script para distribuir el dataset Iris entre los clientes.
Ejecutar este script una vez para generar los archivos de datos para cada cliente.
"""
import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
import os
import json

def distribute_iris_data(num_clients=3, output_dir="../"):
    """
    Distribuye el dataset Iris entre múltiples clientes.
    
    Args:
        num_clients: Número de clientes
        output_dir: Directorio base donde están las carpetas de clientes
    """
    # Cargar dataset Iris
    iris = load_iris()
    X, y = iris.data, iris.target
    
    # Convertir a DataFrame para facilitar el manejo
    df = pd.DataFrame(X, columns=iris.feature_names)
    df['target'] = y
    
    # Mezclar los datos
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Dividir en train y test (80-20)
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['target'])
    
    # Dividir datos de entrenamiento entre clientes
    # Estrategia: distribución estratificada para mantener proporción de clases
    client_data = []
    for i in range(num_clients):
        start_idx = i * len(train_df) // num_clients
        end_idx = (i + 1) * len(train_df) // num_clients if i < num_clients - 1 else len(train_df)
        client_train = train_df.iloc[start_idx:end_idx].copy()
        client_data.append(client_train)
    
    # Guardar datos para cada cliente
    for i, client_train in enumerate(client_data, 1):
        client_dir = os.path.join(output_dir, f"client_0{i}")
        data_dir = os.path.join(client_dir, "data")
        
        # Crear directorio si no existe
        os.makedirs(data_dir, exist_ok=True)
        
        # Guardar datos de entrenamiento
        train_path = os.path.join(data_dir, "train.csv")
        client_train.to_csv(train_path, index=False)
        
        # Guardar datos de test (mismos para todos los clientes)
        test_path = os.path.join(data_dir, "test.csv")
        test_df.to_csv(test_path, index=False)
        
        print(f"Cliente {i}: {len(client_train)} muestras de entrenamiento")
        print(f"  - Clase 0: {sum(client_train['target'] == 0)} muestras")
        print(f"  - Clase 1: {sum(client_train['target'] == 1)} muestras")
        print(f"  - Clase 2: {sum(client_train['target'] == 2)} muestras")
        print(f"  - Datos guardados en: {train_path}")
        print()
    
    # Guardar datos de test (una vez, para referencia)
    print(f"Datos de test: {len(test_df)} muestras (compartidos entre todos los clientes)")
    
    return client_data, test_df

if __name__ == "__main__":
    print("Distribuyendo dataset Iris entre clientes...")
    print("=" * 50)
    distribute_iris_data(num_clients=3)
    print("=" * 50)
    print("Distribución completada!")