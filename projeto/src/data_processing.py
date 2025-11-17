import pandas as pd
import os
import unicodedata
import re
import numpy as np
import ast

def clean_column_names(df):
    new_columns = []
    for col in df.columns:
        cleaned_col = unicodedata.normalize('NFKD', col).encode('ascii', 'ignore').decode('utf-8').lower()
        cleaned_col = re.sub(r'[^a-z0-9_]+', '_', cleaned_col)
        cleaned_col = cleaned_col.strip('_')
        new_columns.append(cleaned_col)
    df.columns = new_columns
    return df

def process_data(raw_data_dir, processed_data_dir):
    os.makedirs(processed_data_dir, exist_ok=True)

    escolas_file = os.path.join(raw_data_dir, 'censo_escolar_escolas_em_2023.csv')
    df_escolas = pd.read_csv(escolas_file)
    print("Colunas do df_escolas antes da limpeza:", df_escolas.columns)
    df_escolas = clean_column_names(df_escolas)
    print("Colunas do df_escolas após a limpeza:", df_escolas.columns)

    aprovacao_cols = [
        'vl_aprovacao_2017_si_4', 'vl_aprovacao_2017_1', 'vl_aprovacao_2017_2', 'vl_aprovacao_2017_3', 'vl_aprovacao_2017_4',
        'vl_aprovacao_2019_si_4', 'vl_aprovacao_2019_1', 'vl_aprovacao_2019_2', 'vl_aprovacao_2019_3', 'vl_aprovacao_2019_4',
        'vl_aprovacao_2021_si_4', 'vl_aprovacao_2021_1', 'vl_aprovacao_2021_2', 'vl_aprovacao_2021_3', 'vl_aprovacao_2021_4',
        'vl_aprovacao_2023_si_4', 'vl_aprovacao_2023_1', 'vl_aprovacao_2023_2', 'vl_aprovacao_2023_3', 'vl_aprovacao_2023_4'
    ]
    
    other_numeric_cols = [
        'vl_indicador_rend_2017', 'vl_indicador_rend_2019', 'vl_indicador_rend_2021', 'vl_indicador_rend_2023',
        'vl_nota_matematica_2017', 'vl_nota_portugues_2017', 'vl_nota_media_2017',
        'vl_nota_matematica_2019', 'vl_nota_portugues_2019', 'vl_nota_media_2019',
        'vl_nota_matematica_2021', 'vl_nota_portugues_2021', 'vl_nota_media_2021',
        'vl_nota_matematica_2023', 'vl_nota_portugues_2023', 'vl_nota_media_2023',
        'vl_observado_2017', 'vl_observado_2019', 'vl_observado_2021', 'vl_observado_2023',
        'vl_projecao_2019', 'vl_projecao_2021'
    ]

    for col in aprovacao_cols:
        if col in df_escolas.columns:
            df_escolas[col] = df_escolas[col].replace('-', np.nan)
            df_escolas[col] = pd.to_numeric(df_escolas[col], errors='coerce')

    for col in other_numeric_cols:
        if col in df_escolas.columns:
            df_escolas[col] = df_escolas[col].replace('-', np.nan)
            df_escolas[col] = pd.to_numeric(df_escolas[col], errors='coerce').fillna(0)

    for year in [2017, 2019, 2021, 2023]:
        aprovacao_col = f'vl_aprovacao_{year}_si_4' 
        evasao_col = f'taxa_evasao_{year}'
        if aprovacao_col in df_escolas.columns:
            df_escolas[evasao_col] = np.where(
                df_escolas[aprovacao_col].notna(),
                100 - df_escolas[aprovacao_col],
                np.nan
            )
        else:
            print(f"Aviso: Coluna {aprovacao_col} não encontrada para derivar a evasão do ano {year}.")

    if 'unnamed_48' in df_escolas.columns:
        df_escolas = df_escolas.drop(columns=['unnamed_48'])
        print("Coluna 'unnamed_48' removida.")

    ibge_municipios_file = os.path.join(raw_data_dir, 'ibge_municipios.csv')
    df_municipios_ibge = pd.read_csv(ibge_municipios_file)
    df_municipios_ibge = clean_column_names(df_municipios_ibge)
    print("Colunas do df_municipios_ibge após a limpeza:", df_municipios_ibge.columns)

    df_escolas['co_municipio'] = df_escolas['co_municipio'].fillna(0).astype(int).astype(str)
    df_municipios_ibge['id'] = df_municipios_ibge['id'].astype(str)

    def extract_ibge_nested_info(df_ibge, col_name):
        df_ibge[col_name] = df_ibge[col_name].astype(str).replace('nan', '{}')
        
        df_ibge[f'{col_name}_id'] = df_ibge[col_name].apply(lambda x: ast.literal_eval(x).get('id') if pd.notna(x) and x != '{}' else np.nan)
        df_ibge[f'{col_name}_nome'] = df_ibge[col_name].apply(lambda x: ast.literal_eval(x).get('nome') if pd.notna(x) and x != '{}' else np.nan)
        return df_ibge

    df_municipios_ibge = extract_ibge_nested_info(df_municipios_ibge, 'microrregiao')
    df_municipios_ibge = extract_ibge_nested_info(df_municipios_ibge, 'regiao_imediata')
    
    df_municipios_ibge = df_municipios_ibge.drop(columns=['microrregiao', 'regiao_imediata'], errors='ignore')

    df_escolas = pd.merge(df_escolas, df_municipios_ibge.drop(columns=['nome'], errors='ignore'),
                          left_on='co_municipio', right_on='id', how='left', suffixes=('', '_ibge'))
    df_escolas = df_escolas.drop(columns=['id_ibge'], errors='ignore')
    print("Colunas do df_escolas após a junção com IBGE e achatamento:", df_escolas.columns)

    df_escolas['rede_encoded'] = df_escolas['rede'].astype('category').cat.codes
    print("Coluna 'rede_encoded' criada.")

    desemprego_file = os.path.join(raw_data_dir, 'censo_taxa_desemprego_2010_municipios.csv')
    if os.path.exists(desemprego_file):
        df_desemprego = pd.read_csv(desemprego_file)
        df_desemprego['co_municipio'] = df_desemprego['co_municipio'].astype(str).str.zfill(6)
        df_escolas['co_municipio_6dig'] = df_escolas['co_municipio'].astype(str).str[:6]
        df_escolas = pd.merge(df_escolas, df_desemprego[['co_municipio', 'taxa_desemprego']],
                             left_on='co_municipio_6dig', right_on='co_municipio', 
                             how='left', suffixes=('', '_desemprego'))
        df_escolas = df_escolas.drop(columns=['co_municipio_desemprego', 'co_municipio_6dig'], errors='ignore')
        df_escolas['taxa_desemprego'] = df_escolas['taxa_desemprego'].fillna(0)
        print(f"Dados de taxa de desemprego (2010) integrados. Escolas com dados: {(df_escolas['taxa_desemprego'] > 0).sum()}")
    else:
        df_escolas['taxa_desemprego'] = 0
        print("Aviso: Arquivo de taxa de desemprego não encontrado. Coluna criada com valores zero.")

    renda_file = os.path.join(raw_data_dir, 'ibge_renda_media_2010_municipios.csv')
    if os.path.exists(renda_file):
        df_renda = pd.read_csv(renda_file)
        if len(df_renda) > 0:
            df_renda['co_municipio'] = df_renda['co_municipio'].astype(str).str.zfill(6)
            df_escolas['co_municipio_6dig'] = df_escolas['co_municipio'].astype(str).str[:6]
            df_escolas = pd.merge(df_escolas, df_renda[['co_municipio', 'renda_media_mensal']],
                                 left_on='co_municipio_6dig', right_on='co_municipio',
                                 how='left', suffixes=('', '_renda'))
            df_escolas = df_escolas.drop(columns=['co_municipio_renda', 'co_municipio_6dig'], errors='ignore')
            df_escolas['renda_media_mensal'] = df_escolas['renda_media_mensal'].fillna(0)
            print(f"Dados de renda média municipal (IBGE 2010) integrados. Escolas com dados: {(df_escolas['renda_media_mensal'] > 0).sum()}")
        else:
            df_escolas['renda_media_mensal'] = 0
            print("Aviso: Arquivo de renda média municipal está vazio. Coluna criada com valores zero.")
    else:
        df_escolas['renda_media_mensal'] = 0
        print("Aviso: Arquivo de renda média municipal não encontrado. Coluna criada com valores zero.")

    print("\n### Informações gerais do DataFrame antes de salvar: ###")
    df_escolas.info()

    output_path = os.path.join(processed_data_dir, 'escolas_em_processed_final.csv')
    df_escolas.to_csv(output_path, index=False)
    print(f"Dados processados finais salvos em: {output_path}")

if __name__ == "__main__":
    RAW_DATA_DIR = "projeto/data/raw/"
    PROCESSED_DATA_DIR = "projeto/data/processed/"
    process_data(RAW_DATA_DIR, PROCESSED_DATA_DIR)
