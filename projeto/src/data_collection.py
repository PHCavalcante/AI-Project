import pandas as pd
import requests
import os

def load_dictionary(dictionary_file):
    try:
        df_dict = pd.read_excel(dictionary_file, sheet_name=0)
        print(f"Dicionário carregado: {len(df_dict)} entradas")
        return df_dict
    except Exception as e:
        print(f"Erro ao carregar dicionário: {e}")
        return None

def extract_ideb_columns(df, dictionary_df=None, file_type='escolas'):
    if file_type in ['escolas', 'municipios']:
        return list(df.columns)
    
    ideb_cols = []
    
    if dictionary_df is not None:
        if 'Classificação' in dictionary_df.columns:
            ideb_in_dict = dictionary_df[dictionary_df['Classificação'].astype(str).str.contains('IDEB', case=False, na=False)]
            if 'Nome da Variável' in dictionary_df.columns:
                ideb_cols_from_dict = ideb_in_dict['Nome da Variável'].astype(str).tolist()
                ideb_cols = [col for col in ideb_cols_from_dict if col in df.columns]
    
    ideb_cols_direct = [col for col in df.columns if 'IDEB' in str(col).upper() or 'ideb' in str(col).lower()]
    
    all_ideb_cols = list(set(ideb_cols + ideb_cols_direct))
    
    id_cols = [col for col in df.columns if any(x in str(col).upper() for x in ['CO_', 'NO_', 'SG_', 'ID_', 'MUNICIPIO', 'ESCOLA', 'UF', 'REGIAO'])]
    
    final_cols = list(set(all_ideb_cols + id_cols))
    
    return final_cols

def collect_inep_data(input_dir, output_dir, dictionary_file=None):
    os.makedirs(output_dir, exist_ok=True)
    
    dictionary_df = None
    if dictionary_file and os.path.exists(dictionary_file):
        dictionary_df = load_dictionary(dictionary_file)
    
    escolas_file = os.path.join(input_dir, 'divulgacao_ensino_medio_escolas_2023.xlsx')
    if os.path.exists(escolas_file):
        df_escolas = pd.read_excel(escolas_file, header=9)
        print(f"Arquivo de escolas: mantendo todas as {len(df_escolas.columns)} colunas (necessárias para processamento)")
        
        output_escolas_path = os.path.join(output_dir, 'censo_escolar_escolas_em_2023.csv')
        df_escolas.to_csv(output_escolas_path, index=False)
        print(f"Dados do Censo Escolar por escola (Ensino Médio) salvos em: {output_escolas_path}")

    municipios_file = os.path.join(input_dir, 'divulgacao_ensino_medio_municipios_2023.xlsx')
    if os.path.exists(municipios_file):
        df_municipios_em = pd.read_excel(municipios_file, header=9)
        print(f"Arquivo de municípios: mantendo todas as {len(df_municipios_em.columns)} colunas")
        
        output_municipios_em_path = os.path.join(output_dir, 'censo_escolar_municipios_em_2023.csv')
        df_municipios_em.to_csv(output_municipios_em_path, index=False)
        print(f"Dados do Censo Escolar por município (Ensino Médio) salvos em: {output_municipios_em_path}")

    ideb_regioes_ufs_file = os.path.join(input_dir, 'divulgacao_regioes_ufs_ideb_2023.xlsx')
    if os.path.exists(ideb_regioes_ufs_file):
        df_ideb_regioes_ufs = pd.read_excel(ideb_regioes_ufs_file, header=9)
        
        ideb_cols = extract_ideb_columns(df_ideb_regioes_ufs, dictionary_df, file_type='regioes')
        if ideb_cols and len(ideb_cols) < len(df_ideb_regioes_ufs.columns):
            df_ideb_regioes_ufs_ideb = df_ideb_regioes_ufs[ideb_cols]
            print(f"Extraídas {len(ideb_cols)} colunas IDEB de {len(df_ideb_regioes_ufs.columns)} colunas totais")
        else:
            df_ideb_regioes_ufs_ideb = df_ideb_regioes_ufs
            print("Mantendo todas as colunas (nenhuma filtragem IDEB aplicada)")
        
        output_ideb_regioes_ufs_path = os.path.join(output_dir, 'ideb_regioes_ufs_2023.csv')
        df_ideb_regioes_ufs_ideb.to_csv(output_ideb_regioes_ufs_path, index=False)
        print(f"Dados do IDEB por regiões e UFs salvos em: {output_ideb_regioes_ufs_path}")

    ideb_brasil_file = os.path.join(input_dir, 'divulgacao_brasil_ideb_2023.xlsx')
    if os.path.exists(ideb_brasil_file):
        df_ideb_brasil = pd.read_excel(ideb_brasil_file, header=9)
        
        ideb_cols = extract_ideb_columns(df_ideb_brasil, dictionary_df, file_type='brasil')
        if ideb_cols and len(ideb_cols) < len(df_ideb_brasil.columns):
            df_ideb_brasil_ideb = df_ideb_brasil[ideb_cols]
            print(f"Extraídas {len(ideb_cols)} colunas IDEB de {len(df_ideb_brasil.columns)} colunas totais")
        else:
            df_ideb_brasil_ideb = df_ideb_brasil
            print("Mantendo todas as colunas (nenhuma filtragem IDEB aplicada)")
        
        output_ideb_brasil_path = os.path.join(output_dir, 'ideb_brasil_2023.csv')
        df_ideb_brasil_ideb.to_csv(output_ideb_brasil_path, index=False)
        print(f"Dados do IDEB Brasil salvos em: {output_ideb_brasil_path}")


def get_ibge_municipalities(output_dir):
    os.makedirs(output_dir, exist_ok=True)
    url = "https://servicodados.ibge.gov.br/api/v1/localidades/municipios"
    response = requests.get(url)
    
    if response.status_code == 200:
        data = response.json()
        df_municipios_ibge = pd.DataFrame(data)
        
        output_path = os.path.join(output_dir, 'ibge_municipios.csv')
        df_municipios_ibge.to_csv(output_path, index=False)
        print(f"Dados de municípios do IBGE salvos em: {output_path}")
    else:
        print(f"Falha ao coletar dados do IBGE. Status code: {response.status_code}")

def collect_desemprego_data(input_file, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    
    df_desemprego = pd.read_csv(input_file, sep=';', encoding='latin1', skiprows=3)
    df_desemprego.columns = df_desemprego.columns.str.strip()
    
    if 'Município' in df_desemprego.columns:
        df_desemprego = df_desemprego.rename(columns={'Município': 'municipio', 
                                                       'Taxa_de_desemprego_16a_e+': 'taxa_desemprego'})
    
    df_desemprego['co_municipio'] = df_desemprego['municipio'].astype(str).str.split().str[0]
    df_desemprego['taxa_desemprego'] = df_desemprego['taxa_desemprego'].astype(str).str.replace(',', '.').astype(float)
    df_desemprego = df_desemprego[['co_municipio', 'taxa_desemprego']]
    
    output_path = os.path.join(output_dir, 'censo_taxa_desemprego_2010_municipios.csv')
    df_desemprego.to_csv(output_path, index=False)
    print(f"Dados de taxa de desemprego (2010) salvos em: {output_path}")

def collect_renda_ibge_2010(input_file, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    
    df_ibge = pd.read_excel(input_file, sheet_name='Planilha1', header=0)
    
    df_renda = df_ibge[df_ibge['ns1:D2C'] == 58].copy()

    df_renda['co_municipio'] = df_renda['ns1:D1C'].astype(str)
    df_renda['renda_media_mensal'] = df_renda['ns1:V'].astype(float)
    df_renda = df_renda[['co_municipio', 'renda_media_mensal']]
    
    output_path = os.path.join(output_dir, 'ibge_renda_media_2010_municipios.csv')
    df_renda.to_csv(output_path, index=False)
    print(f"Dados de renda média municipal (IBGE 2010) salvos em: {output_path}")

def collect_infrastructure_data(input_file, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    
    if not os.path.exists(input_file):
        print(f"Arquivo de infraestrutura não encontrado: {input_file}")
        return
    
    encodings = ['latin-1', 'ISO-8859-1', 'cp1252', 'utf-8-sig']
    df_infra = None
    
    for encoding in encodings:
        df_infra = None
        print(f"Tentando ler arquivo com encoding: {encoding}")
        
        try:
            try:
                df_infra = pd.read_csv(input_file, sep=';', encoding=encoding, 
                                      low_memory=False, on_bad_lines='skip')
            except (TypeError, ValueError):
                try:
                    df_infra = pd.read_csv(input_file, sep=';', encoding=encoding, 
                                          on_bad_lines='skip', engine='python')
                except TypeError:
                    df_infra = pd.read_csv(input_file, sep=';', encoding=encoding, 
                                          error_bad_lines=False,
                                          warn_bad_lines=False, engine='python')
            
            if df_infra is not None and len(df_infra) > 0:
                print(f" Arquivo lido com sucesso usando encoding: {encoding}")
                print(f"  Linhas: {len(df_infra):,}, Colunas: {len(df_infra.columns)}")
                break
            else:
                print(f" Arquivo lido mas está vazio com {encoding}")
                continue
                
        except (UnicodeDecodeError, UnicodeError) as e:
            print(f" Erro de encoding com {encoding}: {str(e)[:100]}")
            continue
        except ValueError as e:
            error_msg = str(e)
            print(f" ValueError com {encoding}: {error_msg[:200]}")
            print(f"  Tentando modo permissivo...")
            
            try:
                try:
                    df_infra = pd.read_csv(input_file, sep=';', encoding=encoding, 
                                          low_memory=False, on_bad_lines='skip',
                                          dtype=str, na_filter=False)
                except (TypeError, ValueError):
                    try:
                        df_infra = pd.read_csv(input_file, sep=';', encoding=encoding, 
                                              on_bad_lines='skip', engine='python',
                                              dtype=str, na_filter=False)
                    except TypeError:
                        df_infra = pd.read_csv(input_file, sep=';', encoding=encoding, 
                                              error_bad_lines=False,
                                              warn_bad_lines=False, engine='python', 
                                              dtype=str, na_filter=False)
                
                if df_infra is not None and len(df_infra) > 0:
                    print(f" Arquivo lido com sucesso (modo permissivo, encoding: {encoding})")
                    print(f"  Linhas: {len(df_infra):,}, Colunas: {len(df_infra.columns)}")
                    break
            except Exception as e2:
                print(f"  Falha em modo permissivo: {type(e2).__name__} - {str(e2)[:100]}")
                continue
        except Exception as e:
            print(f" Erro com {encoding}: {type(e).__name__} - {str(e)[:100]}")
            continue
    
    if df_infra is None:
        print("\nTentando leitura final com configuração muito permissiva...")
        for encoding in ['latin-1', 'ISO-8859-1']:
            try:
                print(f"  Tentando {encoding} em modo muito permissivo...")
                try:
                    df_infra = pd.read_csv(input_file, sep=';', encoding=encoding, 
                                          low_memory=False, on_bad_lines='skip',
                                          dtype=str, na_filter=False,
                                          skipinitialspace=True)
                except (TypeError, ValueError):
                    try:
                        df_infra = pd.read_csv(input_file, sep=';', encoding=encoding, 
                                              on_bad_lines='skip', engine='python',
                                              dtype=str, na_filter=False,
                                              skipinitialspace=True)
                    except TypeError:
                        df_infra = pd.read_csv(input_file, sep=';', encoding=encoding, 
                                              error_bad_lines=False,
                                              warn_bad_lines=False, engine='python', 
                                              dtype=str, na_filter=False,
                                              skipinitialspace=True)
                
                if df_infra is not None and len(df_infra) > 0:
                    print(f" Arquivo lido com sucesso (modo muito permissivo, encoding: {encoding})")
                    print(f"  Linhas: {len(df_infra):,}, Colunas: {len(df_infra.columns)}")
                    break
            except Exception as e:
                print(f"  Falha: {type(e).__name__}")
                continue
    
    if df_infra is None:
        print("Erro: Não foi possível ler o arquivo com nenhum encoding testado.")
        return
    
    output_path = os.path.join(output_dir, 'censo_infraestrutura_escolas_2024.csv')
    df_infra.to_csv(output_path, index=False, encoding='utf-8')
    print(f"Dados de infraestrutura das escolas (2024) salvos em: {output_path}")
    print(f"Total de registros: {len(df_infra):,}")
    print(f"Total de colunas: {len(df_infra.columns)}")

def collect_data(inep_input_dir, raw_output_dir, desemprego_file=None, ibge_2010_file=None, dictionary_file=None, infrastructure_file=None):

    collect_inep_data(inep_input_dir, raw_output_dir, dictionary_file)
    get_ibge_municipalities(raw_output_dir)
    
    if desemprego_file and os.path.exists(desemprego_file):
        collect_desemprego_data(desemprego_file, raw_output_dir)
    
    if ibge_2010_file and os.path.exists(ibge_2010_file):
        collect_renda_ibge_2010(ibge_2010_file, raw_output_dir)
    
    if infrastructure_file and os.path.exists(infrastructure_file):
        collect_infrastructure_data(infrastructure_file, raw_output_dir)
    
    print("Coleta de dados concluída.")

if __name__ == "__main__":
    INEP_INPUT_DIR = "datasets/educação/"
    RAW_OUTPUT_DIR = "projeto/data/raw/"
    DESEMPREGO_FILE = "datasets/censo_taxa_desemprego_2010_municipios.csv"
    IBGE_2010_FILE = "datasets/dataset ibge 2010.xlsx"
    DICTIONARY_FILE = "datasets/INFRAESTRUTURA DAS ESCOLAS/microdados_censo_escolar_2024/Anexos/ANEXO I - Dicionário de Dados/dicionário_dados_educação_básica.xlsx"
    INFRASTRUCTURE_FILE = "datasets/INFRAESTRUTURA DAS ESCOLAS/microdados_censo_escolar_2024/dados/microdados_ed_basica_2024_filtrado(1).csv"
    
    collect_data(INEP_INPUT_DIR, RAW_OUTPUT_DIR, DESEMPREGO_FILE, IBGE_2010_FILE, DICTIONARY_FILE, INFRASTRUCTURE_FILE)
