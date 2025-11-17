import pandas as pd
import os

RAW_DATA_DIR = "projeto/data/raw/"
PROCESSED_DATA_DIR = "projeto/data/processed/"

print("### Processando dados de renda e desemprego ###")

desemprego_file = os.path.join(RAW_DATA_DIR, 'censo_taxa_desemprego_2010_municipios.csv')
if os.path.exists(desemprego_file):
    df_desemprego = pd.read_csv(desemprego_file)
    df_desemprego['co_municipio'] = df_desemprego['co_municipio'].astype(str).str.zfill(7)
    print(f"\nDados de desemprego carregados: {len(df_desemprego)} municípios")
    print(f"Primeiras linhas:\n{df_desemprego.head()}")
    print(f"Média taxa desemprego: {df_desemprego['taxa_desemprego'].mean():.2f}%")
else:
    print(f"Arquivo de desemprego não encontrado: {desemprego_file}")

ibge_2010_file = "datasets/dataset ibge 2010.xlsx"
renda_file = os.path.join(RAW_DATA_DIR, 'ibge_renda_media_2010_municipios.csv')

if os.path.exists(ibge_2010_file):
    try:
        import openpyxl
        print(f"\nProcessando arquivo Excel: {ibge_2010_file}")
        df_ibge = pd.read_excel(ibge_2010_file, sheet_name='Planilha1', header=0)
        print(f"Colunas do Excel: {df_ibge.columns.tolist()[:10]}")
        
        if 'ns1:D2C' in df_ibge.columns:
            df_renda = df_ibge[df_ibge['ns1:D2C'] == 58].copy()
            if len(df_renda) > 0:
                df_renda['co_municipio'] = df_renda['ns1:D1C'].astype(str).str.zfill(7)
                df_renda['renda_media_mensal'] = pd.to_numeric(df_renda['ns1:V'], errors='coerce')
                df_renda = df_renda[['co_municipio', 'renda_media_mensal']].dropna()
                df_renda.to_csv(renda_file, index=False)
                print(f"Dados de renda processados: {len(df_renda)} municípios")
                print(f"Primeiras linhas:\n{df_renda.head()}")
                print(f"Média renda: R$ {df_renda['renda_media_mensal'].mean():.2f}")
            else:
                print("Nenhum dado encontrado com variável 58")
        else:
            print("Coluna 'ns1:D2C' não encontrada no Excel")
            print("Tentando identificar colunas relevantes...")
    
            print(f"\nPrimeiras linhas do Excel:\n{df_ibge.head()}")
    except ImportError:
        print("openpyxl não instalado. Tentando ler CSV existente...")
        if os.path.exists(renda_file):
            df_renda = pd.read_csv(renda_file)
            print(f"Dados de renda do CSV: {len(df_renda)} municípios")
        else:
            print("Arquivo de renda não encontrado e não é possível processar Excel sem openpyxl")
    except Exception as e:
        print(f"Erro ao processar Excel: {e}")
else:
    print(f"Arquivo Excel não encontrado: {ibge_2010_file}")

processed_file = os.path.join(PROCESSED_DATA_DIR, 'escolas_em_processed_final.csv')
if os.path.exists(processed_file):
    print(f"\n### Verificando dados processados ###")
    df_escolas = pd.read_csv(processed_file, nrows=1000)
    df_escolas['co_municipio'] = df_escolas['co_municipio'].astype(str).str.zfill(7)
    
    print(f"Total de escolas (amostra): {len(df_escolas)}")
    print(f"Escolas com taxa_desemprego > 0: {(df_escolas['taxa_desemprego'] > 0).sum()}")
    print(f"Escolas com renda_media_mensal > 0: {(df_escolas['renda_media_mensal'] > 0).sum()}")
    
    municipios_escolas = set(df_escolas['co_municipio'].unique())
    if os.path.exists(desemprego_file):
        municipios_desemprego = set(df_desemprego['co_municipio'].unique())
        match_desemprego = len(municipios_escolas.intersection(municipios_desemprego))
        print(f"\nMunicípios em comum (escolas x desemprego): {match_desemprego} de {len(municipios_escolas)}")
    
    if os.path.exists(renda_file):
        df_renda_check = pd.read_csv(renda_file)
        if len(df_renda_check) > 0:
            df_renda_check['co_municipio'] = df_renda_check['co_municipio'].astype(str).str.zfill(7)
            municipios_renda = set(df_renda_check['co_municipio'].unique())
            match_renda = len(municipios_escolas.intersection(municipios_renda))
            print(f"Municípios em comum (escolas x renda): {match_renda} de {len(municipios_escolas)}")

print("\n### Processamento concluído ###")

