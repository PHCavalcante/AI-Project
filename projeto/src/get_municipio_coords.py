import pandas as pd
import requests
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock

write_lock = Lock()

def get_municipio_centroid(municipio_id):
    try:
        url = f"https://servicodados.ibge.gov.br/api/v3/malhas/municipios/{municipio_id}?formato=application/vnd.geo+json&resolucao=5"
        response = requests.get(url, timeout=8)
        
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
                elif geometry.get('type') == 'MultiPolygon':
                    all_lons = []
                    all_lats = []
                    for polygon in geometry.get('coordinates', []):
                        for coord in polygon[0]:
                            all_lons.append(coord[0])
                            all_lats.append(coord[1])
                    if all_lons and all_lats:
                        lon = sum(all_lons) / len(all_lons)
                        lat = sum(all_lats) / len(all_lats)
                        return lat, lon
    except Exception:
        pass
    
    return None, None

def process_municipio(row, progress_counter):
    municipio_id = str(row['id'])
    lat, lon = get_municipio_centroid(municipio_id)
    
    with write_lock:
        progress_counter[0] += 1
        if progress_counter[0] % 50 == 0:
            print(f"Progresso: {progress_counter[0]}/{progress_counter[1]} ({100*progress_counter[0]/progress_counter[1]:.1f}%)")
    
    if lat is not None and lon is not None:
        return {
            'id': municipio_id,
            'nome': row.get('nome', ''),
            'latitude': lat,
            'longitude': lon
        }
    return None

def try_download_coordinates_from_ibge_api(output_dir):
    try:
        print("Tentando obter coordenadas via API direta do IBGE...")
        url = "https://servicodados.ibge.gov.br/api/v1/localidades/municipios"
        response = requests.get(url, timeout=30)
        
        if response.status_code == 200:
            municipios_data = response.json()
            print(f" Dados de {len(municipios_data)} municípios obtidos da API")
        
            return None
    except Exception as e:
        print(f"  API alternativa não disponível: {e}")
    
    return None

def create_coordinates_database(raw_data_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    
    ibge_file = os.path.join(raw_data_dir, 'ibge_municipios.csv')
    if not os.path.exists(ibge_file):
        print(f"Arquivo {ibge_file} não encontrado!")
        print("Tentando baixar dados de municípios do IBGE...")
        try:
            url = "https://servicodados.ibge.gov.br/api/v1/localidades/municipios"
            response = requests.get(url, timeout=30)
            if response.status_code == 200:
                data = response.json()
                df_municipios = pd.DataFrame(data)
                df_municipios = df_municipios[['id', 'nome']]
                os.makedirs(raw_data_dir, exist_ok=True)
                df_municipios.to_csv(ibge_file, index=False)
                print(f" Dados de municípios baixados e salvos em {ibge_file}")
            else:
                print(f"Erro ao baixar dados: Status {response.status_code}")
                return
        except Exception as e:
            print(f"Erro ao baixar dados de municípios: {e}")
            return
    else:
        df_municipios = pd.read_csv(ibge_file)
        
        if 'id' not in df_municipios.columns:
            print("Erro: Arquivo de municípios não tem coluna 'id'")
            return
    
    coords_file = os.path.join(output_dir, 'municipios_coordenadas.csv')
    
    if os.path.exists(coords_file):
        df_coords = pd.read_csv(coords_file)
        print(f"Arquivo de coordenadas encontrado com {len(df_coords)} municípios.")
        
        missing = df_municipios[~df_municipios['id'].isin(df_coords['id'])]
        if len(missing) == 0:
            print("Todas as coordenadas já estão disponíveis!")
            return df_coords
        else:
            print(f"Faltam {len(missing)} municípios. Buscando coordenadas...")
            df_coords = df_coords.copy()
    else:
        df_coords = pd.DataFrame(columns=['id', 'nome', 'latitude', 'longitude'])
        missing = df_municipios.copy()
    
    print(f"Buscando coordenadas para {len(missing)} municípios...")
    print("Usando paralelização para acelerar o processo (20 requisições simultâneas)...")
    
    new_coords = []
    total = len(missing)
    progress_counter = [0, total]
    
    max_workers = 20
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_row = {
            executor.submit(process_municipio, row, progress_counter): row 
            for _, row in missing.iterrows()
        }
        
        for future in as_completed(future_to_row):
            try:
                result = future.result()
                if result is not None:
                    new_coords.append(result)
            except Exception as e:
                pass
    
    if new_coords:
        df_new = pd.DataFrame(new_coords)
        if len(df_coords) > 0:
            df_coords = pd.concat([df_coords, df_new], ignore_index=True)
        else:
            df_coords = df_new
        df_coords = df_coords.drop_duplicates(subset=['id'], keep='last')
        df_coords.to_csv(coords_file, index=False)
        print(f"\n Coordenadas salvas em: {coords_file}")
        print(f" Total de municípios com coordenadas: {len(df_coords)}")
        print(f" Taxa de sucesso: {len(new_coords)}/{total} ({100*len(new_coords)/total:.1f}%)")
    else:
        print("\n Nenhuma coordenada nova foi obtida.")
        if len(df_coords) > 0:
            print(f" Usando {len(df_coords)} coordenadas já existentes no cache.")
    
    return df_coords

if __name__ == "__main__":
    RAW_DATA_DIR = "projeto/data/raw/"
    OUTPUT_DIR = "projeto/data/processed/"
    create_coordinates_database(RAW_DATA_DIR, OUTPUT_DIR)

