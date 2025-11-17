import pandas as pd
import requests
import json
import os
import time

def get_municipio_coordinates(municipio_id):
    try:
        url = f"https://servicodados.ibge.gov.br/api/v3/malhas/municipios/{municipio_id}?formato=application/vnd.geo+json"
        response = requests.get(url, timeout=10)
        
        if response.status_code == 200:
            data = response.json()
            if 'features' in data and len(data['features']) > 0:
                geometry = data['features'][0].get('geometry', {})
                if geometry.get('type') == 'Polygon':
                    coords = geometry.get('coordinates', [])[0]
                    lons = [c[0] for c in coords]
                    lats = [c[1] for c in coords]
                    lon = sum(lons) / len(lons)
                    lat = sum(lats) / len(lats)
                    return lat, lon
    except Exception as e:
        print(f"Erro ao buscar coordenadas para município {municipio_id}: {e}")
    
    return None, None

def get_coordinates_from_geonames(municipio_id, municipio_nome, uf):
    return None, None

def create_coordinates_database(raw_data_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    
    ibge_file = os.path.join(raw_data_dir, 'ibge_municipios.csv')
    if not os.path.exists(ibge_file):
        print(f"Arquivo {ibge_file} não encontrado!")
        return
    
    df_municipios = pd.read_csv(ibge_file)
    
    coords_file = os.path.join(output_dir, 'municipios_coordenadas.csv')
    
    if os.path.exists(coords_file):
        print(f"Arquivo de coordenadas já existe: {coords_file}")
        return
    
    print("Criando estrutura para coordenadas...")
    print("Nota: Para obter coordenadas reais, é necessário usar uma API de geocodificação")
    print("ou uma base de dados pré-existente de coordenadas brasileiras.")

if __name__ == "__main__":
    RAW_DATA_DIR = "projeto/data/raw/"
    OUTPUT_DIR = "projeto/data/processed/"
    create_coordinates_database(RAW_DATA_DIR, OUTPUT_DIR)

