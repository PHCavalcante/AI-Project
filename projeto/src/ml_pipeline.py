import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

def load_processed_data(processed_data_dir):
    processed_file = os.path.join(processed_data_dir, 'escolas_em_processed_final.csv')
    
    dtypes_spec = {
        'sg_uf': str,
        'co_municipio': str,
        'no_municipio': str,
        'id_escola': str,
        'no_escola': str,
        'rede': str,
        'vl_aprovacao_2017_si_4': float, 'vl_aprovacao_2017_1': float, 'vl_aprovacao_2017_2': float, 
        'vl_aprovacao_2017_3': float, 'vl_aprovacao_2017_4': float,
        'vl_indicador_rend_2017': float, 'vl_aprovacao_2019_si_4': float, 'vl_aprovacao_2019_1': float, 
        'vl_aprovacao_2019_2': float, 'vl_aprovacao_2019_3': float,
        'vl_aprovacao_2019_4': float, 'vl_indicador_rend_2019': float, 'vl_aprovacao_2021_si_4': float, 
        'vl_aprovacao_2021_1': float,
        'vl_aprovacao_2021_2': float, 'vl_aprovacao_2021_3': float, 'vl_aprovacao_2021_4': float, 
        'vl_indicador_rend_2021': float,
        'vl_aprovacao_2023_si_4': float, 'vl_aprovacao_2023_1': float, 'vl_aprovacao_2023_2': float, 
        'vl_aprovacao_2023_3': float,
        'vl_aprovacao_2023_4': float, 'vl_indicador_rend_2023': float, 'vl_nota_matematica_2017': float, 
        'vl_nota_portugues_2017': float,
        'vl_nota_media_2017': float, 'vl_nota_matematica_2019': float, 'vl_nota_portugues_2019': float, 
        'vl_nota_media_2019': float,
        'vl_nota_matematica_2021': float, 'vl_nota_portugues_2021': float, 'vl_nota_media_2021': float, 
        'vl_nota_matematica_2023': float,
        'vl_nota_portugues_2023': float, 'vl_nota_media_2023': float, 'vl_observado_2017': float, 
        'vl_observado_2019': float,
        'vl_observado_2021': float, 'vl_observado_2023': float, 'vl_projecao_2019': float, 
        'vl_projecao_2021': float,
        'taxa_evasao_2017': float, 'taxa_evasao_2019': float, 'taxa_evasao_2021': float, 
        'taxa_evasao_2023': float,
        'id': str, 'nome': str, 'microrregiao': str, 'regiao_imediata': str,
        'taxa_desemprego': float, 'renda_media_mensal': float
    }
    
    df = pd.read_csv(processed_file, dtype=dtypes_spec)
    print(f"Dados carregados: {len(df)} registros")
    return df

def clean_data_for_ml(df):
    df_clean = df.copy()
    
    df_clean = df_clean.dropna(subset=['taxa_evasao_2023'])
    print(f"Após remover registros sem taxa_evasao_2023: {len(df_clean)} registros")
    
    df_clean = df_clean[(df_clean['taxa_evasao_2023'] >= 0) & (df_clean['taxa_evasao_2023'] <= 100)]
    print(f"Após remover valores inválidos de evasão: {len(df_clean)} registros")
    
    threshold_evasao = 20.0
    df_clean['alta_evasao'] = (df_clean['taxa_evasao_2023'] >= threshold_evasao).astype(int)
    
    print(f"\nDistribuição da variável alvo:")
    print(df_clean['alta_evasao'].value_counts())
    print(f"Proporção: {df_clean['alta_evasao'].mean():.2%}")
    
    return df_clean

def select_features(df):    
    exclude_features = [
        'sg_uf', 'co_municipio', 'no_municipio', 'id_escola', 'no_escola', 'rede',
        'id', 'nome', 'microrregiao', 'regiao_imediata', 'microrregiao_nome', 'regiao_imediata_nome',
        'vl_aprovacao_2023_si_4', 'vl_aprovacao_2023_1', 'vl_aprovacao_2023_2', 
        'vl_aprovacao_2023_3', 'vl_aprovacao_2023_4',
        'vl_indicador_rend_2023',
        'taxa_evasao_2023', 'alta_evasao',
        'vl_observado_2023',
        'vl_nota_matematica_2023', 'vl_nota_portugues_2023', 'vl_nota_media_2023',
    ]
    
    numeric_features = df.select_dtypes(include=[np.number]).columns.tolist()
    feature_cols = [col for col in numeric_features if col not in exclude_features]
    
    feature_cols = list(dict.fromkeys(feature_cols))
    
    print(f"\nFeatures selecionadas ({len(feature_cols)}):")
    print(feature_cols)
    
    return feature_cols

def train_model(X_train, y_train, X_val, y_val):
    print("\n### Treinando modelo GradientBoostingClassifier ###")
    
    model = GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=5,
        random_state=42,
        subsample=0.8,
        verbose=1
    )
    
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_val)
    y_pred_proba = model.predict_proba(X_val)[:, 1]
    
    print("\n### Métricas de Avaliação (Validação) ###")
    print(f"Acurácia: {accuracy_score(y_val, y_pred):.4f}")
    print(f"Precisão: {precision_score(y_val, y_pred):.4f}")
    print(f"Recall: {recall_score(y_val, y_pred):.4f}")
    print(f"F1-Score: {f1_score(y_val, y_pred):.4f}")
    
    print("\n### Relatório de Classificação ###")
    print(classification_report(y_val, y_pred, target_names=['Baixa Evasão', 'Alta Evasão']))
    
    print("\n### Matriz de Confusão ###")
    print(confusion_matrix(y_val, y_pred))
    
    return model

def get_feature_importance(model, feature_names):
    importances = model.feature_importances_
    feature_importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values('importance', ascending=False)
    
    print("\n### Top 15 Features mais Importantes ###")
    print(feature_importance_df.head(15))
    
    return feature_importance_df

def main():
    processed_data_dir = "projeto/data/processed/"
    models_dir = "projeto/data/models/"
    os.makedirs(models_dir, exist_ok=True)
    
    print("### 1. Carregando dados processados ###")
    df = load_processed_data(processed_data_dir)
    
    print("\n### 2. Limpando dados para ML ###")
    df_clean = clean_data_for_ml(df)
    
    print("\n### 3. Selecionando features ###")
    feature_cols = select_features(df_clean)
    
    print("\n### 4. Preparando dados para treinamento ###")
    X = df_clean[feature_cols].fillna(0)
    y = df_clean['alta_evasao']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
    )
    
    print(f"Tamanho do conjunto de treino: {len(X_train)}")
    print(f"Tamanho do conjunto de validação: {len(X_val)}")
    print(f"Tamanho do conjunto de teste: {len(X_test)}")
    
    print("\n### 5. Treinando modelo ###")
    model = train_model(X_train, y_train, X_val, y_val)
    
    print("\n### 6. Avaliando no conjunto de teste ###")
    y_test_pred = model.predict(X_test)
    print(f"Acurácia (Teste): {accuracy_score(y_test, y_test_pred):.4f}")
    print(f"Precisão (Teste): {precision_score(y_test, y_test_pred):.4f}")
    print(f"Recall (Teste): {recall_score(y_test, y_test_pred):.4f}")
    print(f"F1-Score (Teste): {f1_score(y_test, y_test_pred):.4f}")
    
    print("\n### 7. Analisando importância das features ###")
    feature_importance_df = get_feature_importance(model, feature_cols)
    
    print("\n### 8. Salvando modelo ###")
    model_path = os.path.join(models_dir, 'gradient_boosting_evasao_model.joblib')
    joblib.dump(model, model_path)
    print(f"Modelo salvo em: {model_path}")
    
    feature_list_path = os.path.join(models_dir, 'feature_list.txt')
    with open(feature_list_path, 'w') as f:
        f.write('\n'.join(feature_cols))
    print(f"Lista de features salva em: {feature_list_path}")
    
    importance_path = os.path.join(models_dir, 'feature_importance.csv')
    feature_importance_df.to_csv(importance_path, index=False)
    print(f"Importância das features salva em: {importance_path}")
    
    print("\n### Pipeline de ML concluído! ###")

if __name__ == "__main__":
    main()

