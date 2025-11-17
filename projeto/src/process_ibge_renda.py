import pandas as pd
import os
import sys

def process_ibge_renda(input_file, output_file):
    try:
        try:
            import openpyxl
        except ImportError:
            print("Instalando openpyxl...")
            import subprocess
            subprocess.check_call([sys.executable, "-m", "pip", "install", "openpyxl"])
            import openpyxl
        
        print(f"Processando arquivo: {input_file}")
        
        df_ibge = pd.read_excel(input_file, sheet_name='Planilha1', header=0)
        print(f"Colunas encontradas: {df_ibge.columns.tolist()[:10]}")
        print(f"Total de linhas: {len(df_ibge)}")
        
        if 'Variável (Código)' in df_ibge.columns and 'Município (Código)' in df_ibge.columns and 'Valor' in df_ibge.columns:
            print("Filtrando por variável 58 (rendimento médio mensal)...")

            df_renda = df_ibge[df_ibge['Variável (Código)'] == 58].copy()
            print(f"Linhas com variável 58: {len(df_renda)}")
            
            if len(df_renda) > 0:
                df_renda['co_municipio'] = df_renda['Município (Código)'].astype(str).str[:6].str.zfill(6)
                df_renda['renda_media_mensal'] = pd.to_numeric(df_renda['Valor'], errors='coerce')
                
                df_renda = df_renda.groupby('co_municipio')['renda_media_mensal'].mean().reset_index()
                
                df_renda = df_renda.dropna()
                
                os.makedirs(os.path.dirname(output_file), exist_ok=True)
                df_renda.to_csv(output_file, index=False)
                
                print(f"\nDados de renda processados com sucesso!")
                print(f"Total de municípios: {len(df_renda)}")
                print(f"Média de renda: R$ {df_renda['renda_media_mensal'].mean():.2f}")
                print(f"Renda mínima: R$ {df_renda['renda_media_mensal'].min():.2f}")
                print(f"Renda máxima: R$ {df_renda['renda_media_mensal'].max():.2f}")
                print(f"\nPrimeiras linhas:")
                print(df_renda.head(10))
                print(f"\nArquivo salvo em: {output_file}")
                return True
            else:
                print("Nenhum dado encontrado com variável 58")
                print("Variáveis disponíveis:", df_ibge['Variável (Código)'].unique()[:20])
                return False
        else:
            print("Colunas esperadas não encontradas. Estrutura do arquivo:")
            print("\nPrimeiras linhas do arquivo:")
            print(df_ibge.head(10))
            print("\nColunas disponíveis:")
            print(df_ibge.columns.tolist())
            return False
            
    except Exception as e:
        print(f"Erro ao processar arquivo: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    input_file = "datasets/dataset ibge 2010.xlsx"
    output_file = "projeto/data/raw/ibge_renda_media_2010_municipios.csv"
    
    if os.path.exists(input_file):
        success = process_ibge_renda(input_file, output_file)
        if success:
            print("\n Processamento concluído com sucesso!")
        else:
            print("\n Falha no processamento. Verifique o arquivo Excel.")
    else:
        print(f"Arquivo não encontrado: {input_file}")

