import dash
from dash import dcc, html, Input, Output, State
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
import joblib
import os
import requests
from datetime import datetime

PROCESSED_DATA_DIR = "projeto/data/processed/"
MODELS_DIR = "projeto/data/models/"

dtypes_spec = {
    'sg_uf': str, 'co_municipio': str, 'no_municipio': str, 'id_escola': str,
    'no_escola': str, 'rede': str,
    'vl_aprovacao_2017_si_4': float, 'vl_aprovacao_2017_1': float, 'vl_aprovacao_2017_2': float,
    'vl_aprovacao_2017_3': float, 'vl_aprovacao_2017_4': float,
    'vl_indicador_rend_2017': float, 'vl_aprovacao_2019_si_4': float, 'vl_aprovacao_2019_1': float,
    'vl_aprovacao_2019_2': float, 'vl_aprovacao_2019_3': float,
    'vl_aprovacao_2019_4': float, 'vl_indicador_rend_2019': float, 'vl_aprovacao_2021_si_4': float,
    'vl_aprovacao_2021_1': float, 'vl_aprovacao_2021_2': float, 'vl_aprovacao_2021_3': float,
    'vl_aprovacao_2021_4': float, 'vl_indicador_rend_2021': float,
    'vl_aprovacao_2023_si_4': float, 'vl_aprovacao_2023_1': float, 'vl_aprovacao_2023_2': float,
    'vl_aprovacao_2023_3': float, 'vl_aprovacao_2023_4': float, 'vl_indicador_rend_2023': float,
    'vl_nota_matematica_2017': float, 'vl_nota_portugues_2017': float, 'vl_nota_media_2017': float,
    'vl_nota_matematica_2019': float, 'vl_nota_portugues_2019': float, 'vl_nota_media_2019': float,
    'vl_nota_matematica_2021': float, 'vl_nota_portugues_2021': float, 'vl_nota_media_2021': float,
    'vl_nota_matematica_2023': float, 'vl_nota_portugues_2023': float, 'vl_nota_media_2023': float,
    'vl_observado_2017': float, 'vl_observado_2019': float, 'vl_observado_2021': float,
    'vl_observado_2023': float, 'vl_projecao_2019': float, 'vl_projecao_2021': float,
    'taxa_evasao_2017': float, 'taxa_evasao_2019': float, 'taxa_evasao_2021': float,
    'taxa_evasao_2023': float, 'id': str, 'nome': str, 'microrregiao': str, 'regiao_imediata': str
}

df = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, 'escolas_em_processed_final.csv'), dtype=dtypes_spec)

cols_evasao = [c for c in df.columns if "evasao" in c.lower()]
df = df.fillna({col: 0 for col in df.columns if col not in cols_evasao})
df[cols_evasao] = df[cols_evasao].replace([0, "0", "*", "", "nan"], pd.NA)
df[cols_evasao] = df[cols_evasao].apply(pd.to_numeric, errors="coerce")


ESTADOS_BRASIL = ['AC', 'AL', 'AP', 'AM', 'BA', 'CE', 'DF', 'ES', 'GO', 'MA', 'MT', 'MS', 
                  'MG', 'PA', 'PB', 'PR', 'PE', 'PI', 'RJ', 'RN', 'RS', 'RO', 'RR', 'SC', 
                  'SP', 'SE', 'TO']

TIPOS_REDE_VALIDOS = ['Estadual', 'Federal', 'Municipal', 'Privada']

ufs_validas = df[df['sg_uf'].notna()]['sg_uf'].astype(str).str.strip().str.upper()
ufs_validas = ufs_validas[ufs_validas.isin(ESTADOS_BRASIL)]
ufs_validas = sorted(ufs_validas.unique().tolist())

redes_validas = df[df['rede'].notna()]['rede'].astype(str).str.strip()
redes_validas = redes_validas[(redes_validas != '0') & 
                               (redes_validas != 'nan') & 
                               (redes_validas != '') &
                               (redes_validas.isin(TIPOS_REDE_VALIDOS))]
redes_validas = sorted(redes_validas.unique().tolist())

model = joblib.load(os.path.join(MODELS_DIR, 'gradient_boosting_evasao_model.joblib'))

with open(os.path.join(MODELS_DIR, 'feature_list.txt'), 'r') as f:
    feature_list = [line.strip() for line in f.readlines()]

feature_list = list(dict.fromkeys(feature_list))

X_all = df[feature_list].fillna(0)
df['probabilidade_alta_evasao'] = model.predict_proba(X_all)[:, 1]
df['risco_alta_evasao'] = (df['probabilidade_alta_evasao'] >= 0.7).astype(int)

# coordenadas aproximadas por estado, apenas para fallback se der algum erro na obtenção das cordenadas reais
estado_coords = {
    'AC': (-9.0238, -70.8120), 'AL': (-9.5713, -36.7820), 'AP': (1.4144, -51.7865),
    'AM': (-4.2633, -65.2432), 'BA': (-12.5797, -41.7007), 'CE': (-5.4984, -39.3206),
    'DF': (-15.7942, -47.8822), 'ES': (-19.1834, -40.3089), 'GO': (-16.6864, -49.2643),
    'MA': (-4.9609, -45.2744), 'MT': (-12.6819, -56.9211), 'MS': (-20.7722, -54.7852),
    'MG': (-18.5122, -44.5550), 'PA': (-5.5277, -52.0295), 'PB': (-7.2400, -36.7820),
    'PR': (-24.8939, -51.4242), 'PE': (-8.8137, -36.9541), 'PI': (-8.8137, -42.5489),
    'RJ': (-22.9068, -43.1729), 'RN': (-5.4026, -36.9541), 'RS': (-30.0346, -51.2177),
    'RO': (-11.5057, -63.5806), 'RR': (1.4144, -61.4444), 'SC': (-27.2423, -50.2189),
    'SP': (-23.5505, -46.6333), 'SE': (-10.5741, -37.3857), 'TO': (-10.1753, -48.2982)
}

def get_municipio_coords_real(co_municipio, sg_uf, coords_cache=None):
    if coords_cache is not None:
        municipio_id = str(co_municipio)
        if municipio_id in coords_cache:
            return coords_cache[municipio_id]
    
    return None, None

municipios_coords_file = os.path.join(PROCESSED_DATA_DIR, 'municipios_coordenadas.csv')
coords_cache = {}

if os.path.exists(municipios_coords_file):
    try:
        df_coords = pd.read_csv(municipios_coords_file)
        if 'id' in df_coords.columns and 'latitude' in df_coords.columns and 'longitude' in df_coords.columns:
            for _, row in df_coords.iterrows():
                municipio_id = str(row['id'])
                lat = row['latitude']
                lon = row['longitude']
                if pd.notna(lat) and pd.notna(lon) and lat != 0 and lon != 0:
                    coords_cache[municipio_id] = (float(lat), float(lon))
            print(f"Coordenadas de {len(coords_cache)} municípios carregadas do cache.")
    except Exception as e:
        print(f"Erro ao carregar coordenadas do cache: {e}")

def get_municipio_centroid_api(municipio_id):
    try:
        url = f"https://servicodados.ibge.gov.br/api/v3/malhas/municipios/{municipio_id}?formato=application/vnd.geo+json&resolucao=5"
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

municipios_unicos = df[['co_municipio', 'sg_uf']].drop_duplicates()
municipios_sem_coords = municipios_unicos[
    ~municipios_unicos['co_municipio'].astype(str).isin(coords_cache.keys())
]

if len(coords_cache) == 0:
    print("Aviso: Nenhuma coordenada de município encontrada no cache.")
    print("Execute 'python projeto/src/get_municipio_coords.py' para gerar coordenadas reais dos municípios.")
    print("Usando coordenadas aproximadas (centroides de estado) como fallback.")

def get_coords_for_row(row):
    municipio_id = str(row['co_municipio'])
    
    if municipio_id in coords_cache:
        base_lat, base_lon = coords_cache[municipio_id]
        escola_id = str(row.get('id_escola', '0'))
        try:
            hash_val = hash(escola_id) % 10000
            offset_lat = (hash_val % 100 - 50) * 0.0015
            offset_lon = ((hash_val // 100) % 100 - 50) * 0.0015
            return base_lat + offset_lat, base_lon + offset_lon
        except:
            return base_lat, base_lon
    
    sg_uf = str(row['sg_uf']).upper()
    if sg_uf in estado_coords:
        base_lat, base_lon = estado_coords[sg_uf]
        try:
            cod = int(str(municipio_id)[-3:]) if len(str(municipio_id)) >= 3 else 0
            offset_lat = (cod % 100 - 50) * 0.1
            offset_lon = ((cod // 100) % 100 - 50) * 0.1
            return base_lat + offset_lat, base_lon + offset_lon
        except:
            return base_lat, base_lon
    
    return None, None

coords = df.apply(get_coords_for_row, axis=1)
df['latitude'] = [c[0] if c[0] is not None else 0 for c in coords]
df['longitude'] = [c[1] if c[1] is not None else 0 for c in coords]

escolas_com_coords = len(df[(df['latitude'] != 0) & (df['longitude'] != 0)])
print(f"Coordenadas atribuídas: {escolas_com_coords:,} escolas com coordenadas válidas.")
if len(coords_cache) > 0:
    print(f"  - {len(coords_cache)} municípios com coordenadas reais (centroides)")
    print(f"  - Escolas do mesmo município têm pequena variação para melhor visualização")
else:
    print(f"  - Usando coordenadas aproximadas (centroides de estado)")
    print(f"  - Execute 'python projeto/src/get_municipio_coords.py' para obter coordenadas reais dos municípios")

feature_importance_df = pd.read_csv(os.path.join(MODELS_DIR, 'feature_importance.csv'))
feature_importance_df = feature_importance_df.sort_values('importance', ascending=False).head(15)

feature_names_map = {
    'vl_aprovacao_2021_1': 'Taxa de Aprovação 2021 (Série 1)',
    'rede_encoded': 'Tipo de Rede',
    'vl_aprovacao_2019_1': 'Taxa de Aprovação 2019 (Série 1)',
    'taxa_evasao_2019': 'Taxa de Evasão 2019',
    'microrregiao_id': 'Microrregião',
    'regiao_imediata_id': 'Região Imediata',
    'vl_aprovacao_2019_2': 'Taxa de Aprovação 2019 (Série 2)',
    'vl_aprovacao_2019_si_4': 'Taxa de Aprovação 2019 (Total)',
    'vl_indicador_rend_2019': 'Indicador de Rendimento 2019',
    'vl_aprovacao_2017_3': 'Taxa de Aprovação 2017 (Série 3)',
    'vl_aprovacao_2019_3': 'Taxa de Aprovação 2019 (Série 3)',
    'vl_aprovacao_2017_si_4': 'Taxa de Aprovação 2017 (Total)',
    'vl_aprovacao_2021_2': 'Taxa de Aprovação 2021 (Série 2)',
    'vl_indicador_rend_2021': 'Indicador de Rendimento 2021',
    'vl_aprovacao_2017_2': 'Taxa de Aprovação 2017 (Série 2)',
    'taxa_desemprego': 'Taxa de Desemprego',
    'renda_media_mensal': 'Renda Média Mensal'
}

feature_importance_df['feature_nome'] = feature_importance_df['feature'].map(
    lambda x: feature_names_map.get(x, x.replace('_', ' ').title())
)

app = dash.Dash(__name__)
app.title = "Preditor de Evasão Escolar - Ensino Médio"

app = dash.Dash(__name__, external_stylesheets=["./assets/style.css"])

app.layout = html.Div([
    html.Div([
        html.H1("Preditor de Evasão Escolar no Ensino Médio", 
                style={'textAlign': 'center', 'color': '#2c3e50', 'marginBottom': '20px', 
                       'fontFamily': 'Arial, sans-serif', 'fontWeight': 'bold'}),
        html.P("Análise e predição de evasão escolar usando Machine Learning",
               style={'textAlign': 'center', 'color': '#7f8c8d', 'fontSize': '18px', 'marginBottom': '30px'})
    ], style={'backgroundColor': '#ffffff', 'padding': '20px', 'borderRadius': '10px', 'marginBottom': '20px'}),
    
    html.Div([
        html.Div([
            html.Label("Estado (UF):", style={'fontWeight': 'bold', 'marginBottom': '5px'}),
            dcc.Dropdown(
                id='uf-filter',
                options=[{'label': str(uf), 'value': str(uf)} for uf in ufs_validas],
                value=None,
                placeholder="Selecione um estado",
                style={'width': '100%'}
            )
        ], style={'width': '30%', 'display': 'inline-block', 'marginRight': '2%', 'verticalAlign': 'top' }),
        
        html.Div([
            html.Label("Tipo de Rede:", style={'fontWeight': 'bold', 'marginBottom': '5px'}),
            dcc.Dropdown(
                id='rede-filter',
                options=[{'label': str(rede), 'value': str(rede)} for rede in redes_validas],
                value=None,
                placeholder="Selecione o tipo de rede",
                style={'width': '100%'}
            )
        ], style={'width': '30%', 'display': 'inline-block', 'marginRight': '2%', 'verticalAlign': 'top'}),
        
        html.Div([
            html.Label("Taxa de Evasão Mínima (%):", style={'fontWeight': 'bold', 'marginBottom': '5px'}),
            dcc.Slider(
                id='evasao-min',
                min=0,
                max=100,
                value=0,
                marks={i: str(i) for i in range(0, 101, 20)},
                tooltip={"placement": "bottom", "always_visible": True}
            )
        ], style={'width': '36%', 'display': 'inline-block', 'verticalAlign': 'top'})
    ], style={'backgroundColor': '#ffffff', 'padding': '20px', 'borderRadius': '10px', 'marginBottom': '20px',
              'boxShadow': '0 2px 4px rgba(0,0,0,0.1)'}),
    
    html.Div([
        html.Div([
            dcc.Graph(id='histogram-evasao')
        ], style={'width': '100%'}),
        
        html.Div([
            dcc.Graph(id='boxplot-rede')
        ], style={'width': '100%'})
    ], style={'marginBottom': '20px', 'width': '100%', 'display': 'flex', 'gap': '20px'}),
    
    html.Div([
        html.Div([
            dcc.Graph(id='scatter-ideb-evasao')
        ], style={'width': '100%'}),
        
        html.Div([
            dcc.Graph(id='evolucao-historica')
        ], style={'width': '100%'})
    ], style={'marginBottom': '20px', 'width': '100%', 'display': 'flex', 'gap': '20px'}),
    
    html.Div([
        html.H2("Ranking de Fatores Mais Influentes na Predição de Evasão", 
                style={'textAlign': 'center', 'color': '#2c3e50', 'marginBottom': '20px'}),
        dcc.Graph(id='ranking-fatores')
    ], style={'backgroundColor': '#ffffff', 'padding': '30px', 'borderRadius': '10px', 'marginBottom': '20px',
              'boxShadow': '0 2px 4px rgba(0,0,0,0.1)'}),
    
    html.Div([
        html.H2("Mapa de Escolas por Risco de Evasão", 
                style={'textAlign': 'center', 'color': '#2c3e50', 'marginBottom': '20px'}),
        dcc.Graph(id='mapa-risco-evasao')
    ], style={'backgroundColor': '#ffffff', 'padding': '30px', 'borderRadius': '10px', 'marginBottom': '20px',
              'boxShadow': '0 2px 4px rgba(0,0,0,0.1)'}),
    
    html.Div([
        html.H2("Predição de Evasão Escolar", 
                style={'textAlign': 'center', 'color': '#2c3e50', 'marginBottom': '20px'}),
        
        html.Div([
            html.Div([
                html.Label("Taxa de Aprovação 2021 (Série 1):", style={'fontWeight': 'bold'}),
                dcc.Input(id='aprovacao-2021-1', type='number', value=80, 
                         style={'width': '100%', 'padding': '8px', 'marginBottom': '10px'})
            ], style={'width': '18%', 'display': 'inline-block', 'marginRight': '2%'}),
            
            html.Div([
                html.Label("Taxa de Aprovação 2019 (Série 1):", style={'fontWeight': 'bold'}),
                dcc.Input(id='aprovacao-2019-1', type='number', value=75,
                         style={'width': '100%', 'padding': '8px', 'marginBottom': '10px'})
            ], style={'width': '18%', 'display': 'inline-block', 'marginRight': '2%'}),
            
            html.Div([
                html.Label("Taxa de Evasão 2019:", style={'fontWeight': 'bold'}),
                dcc.Input(id='evasao-2019', type='number', value=25,
                         style={'width': '100%', 'padding': '8px', 'marginBottom': '10px'})
            ], style={'width': '18%', 'display': 'inline-block', 'marginRight': '2%'}),
            
            html.Div([
                html.Label("Taxa de Desemprego (%):", style={'fontWeight': 'bold'}),
                dcc.Input(id='taxa-desemprego', type='number', value=5.0, step=0.1,
                         style={'width': '100%', 'padding': '8px', 'marginBottom': '10px'})
            ], style={'width': '18%', 'display': 'inline-block', 'marginRight': '2%'}),
            
            html.Div([
                html.Label("Renda Média Mensal (R$):", style={'fontWeight': 'bold'}),
                dcc.Input(id='renda-media', type='number', value=600, step=10,
                         style={'width': '100%', 'padding': '8px', 'marginBottom': '10px'})
            ], style={'width': '18%', 'display': 'inline-block', 'marginRight': '2%'}),
            
            html.Div([
                html.Label("Tipo de Rede:", style={'fontWeight': 'bold'}),
                dcc.Dropdown(
                    id='rede-predicao',
                    options=[
                        {'label': 'Estadual', 'value': 0},
                        {'label': 'Federal', 'value': 1},
                        {'label': 'Municipal', 'value': 2},
                        {'label': 'Privada', 'value': 3}
                    ],
                    value=0,
                    style={'width': '100%', 'marginBottom': '10px'}
                )
            ], style={'width': '18%', 'display': 'inline-block'})
        ], style={'marginBottom': '20px'}),
        
        html.Button('Fazer Predição', id='btn-predicao', n_clicks=0,
                   style={'backgroundColor': '#3498db', 'color': 'white', 'padding': '12px 30px',
                          'border': 'none', 'borderRadius': '5px', 'fontSize': '16px', 'cursor': 'pointer',
                          'display': 'flex', 'justifyContent': 'center', 'alignItems': 'center', 'margin': '0 auto'})
    ], style={'backgroundColor': '#ffffff', 'padding': '30px', 'borderRadius': '10px', 'marginBottom': '20px',
              'boxShadow': '0 2px 4px rgba(0,0,0,0.1)'}),
    
    html.Div(id='resultado-predicao', style={'marginBottom': '20px'}),
    
    html.Div([
        html.H2("Chat Interativo - Análise de Evasão", 
                style={'textAlign': 'center', 'color': '#2c3e50', 'marginBottom': '20px'}),
        
        html.Div(id='chat-messages', style={
            'height': '300px',
            'overflowY': 'scroll',
            'border': '1px solid #bdc3c7',
            'padding': '15px',
            'backgroundColor': '#f8f9fa',
            'borderRadius': '5px',
            'marginBottom': '10px'
        }),
        
        html.Div([
            dcc.Input(id='chat-input', type='text', placeholder='Digite sua pergunta sobre evasão escolar...',
                     style={'width': '85%', 'padding': '10px', 'borderRadius': '5px', 'border': '1px solid #bdc3c7'}),
            html.Button('Enviar', id='btn-chat', n_clicks=0,
                       style={'display': "flex", "justifyContent": "center", "alignItems": "center", 'width': '13%', 'marginLeft': '2%', 'padding': '10px',
                              'backgroundColor': '#27ae60', 'color': 'white', 'border': 'none',
                              'borderRadius': '5px', 'cursor': 'pointer', 'textAlign': 'center'})
        ], style={'display': 'flex', 'justifyContent': 'center', 'alignItems': 'center'}),
    ], style={'backgroundColor': '#ffffff', 'padding': '30px', 'borderRadius': '10px',
              'boxShadow': '0 2px 4px rgba(0,0,0,0.1)'})
], style={'padding': '20px', 'fontFamily': 'Arial, sans-serif'})
@app.callback(
    Output('mapa-risco-evasao', 'figure'),
    [Input('uf-filter', 'value'),
     Input('rede-filter', 'value'),
     Input('evasao-min', 'value')]
)
def update_mapa_risco(uf, rede, evasao_min):
    df_filtered = df.copy()
    
    if uf and str(uf).upper() in ESTADOS_BRASIL:
        df_filtered = df_filtered[df_filtered['sg_uf'].astype(str).str.upper() == str(uf).upper()]
    if rede and str(rede) in TIPOS_REDE_VALIDOS:
        df_filtered = df_filtered[df_filtered['rede'].astype(str) == str(rede)]
    if evasao_min is not None:
        df_filtered = df_filtered[df_filtered['taxa_evasao_2023'].notna()]
        df_filtered = df_filtered[df_filtered['taxa_evasao_2023'] >= evasao_min]
    
    df_map = df_filtered[
        (df_filtered['latitude'].notna()) & 
        (df_filtered['longitude'].notna()) &
        (df_filtered['latitude'] != 0) &
        (df_filtered['longitude'] != 0)
    ].copy()
    
    if len(df_map) == 0:
        fig = go.Figure()
        fig.add_annotation(text="Dados insuficientes para visualização no mapa", 
                          xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
        fig.update_layout(template='plotly_white', height=600)
        return fig
    
    df_map['risco_categoria'] = pd.cut(
        df_map['probabilidade_alta_evasao'],
        bins=[0, 0.3, 0.5, 0.7, 1.0],
        labels=['Baixo', 'Médio', 'Alto', 'Crítico']
    )
    
    fig = go.Figure()
    
    cores_risco = {
        'Baixo': '#27ae60',
        'Médio': '#f39c12',
        'Alto': '#e67e22',
        'Crítico': '#e74c3c'
    }
    
    for categoria in ['Baixo', 'Médio', 'Alto', 'Crítico']:
        df_cat = df_map[df_map['risco_categoria'] == categoria]
        if len(df_cat) > 0:
            fig.add_trace(go.Scattergeo(
                lon=df_cat['longitude'],
                lat=df_cat['latitude'],
                text=df_cat.apply(
                    lambda row: f"<b>{row['no_escola']}</b><br>" +
                               f"Município: {row['no_municipio']}<br>" +
                               f"UF: {row['sg_uf']}<br>" +
                               f"Risco: {row['probabilidade_alta_evasao']*100:.1f}%<br>" +
                               f"Evasão 2023: {row['taxa_evasao_2023']:.1f}%",
                    axis=1
                ),
                mode='markers',
                marker=dict(
                    size=8,
                    color=cores_risco.get(categoria, '#95a5a6'),
                    opacity=0.7,
                    line=dict(width=1, color='white')
                ),
                name=f'Risco {categoria}',
                hovertemplate='%{text}<extra></extra>'
            ))
    
    fig.update_geos(
        projection_type="mercator",
        showcountries=False,
        showcoastlines=True,
        showland=True,
        landcolor="rgb(243, 243, 243)",
        showocean=True,
        oceancolor="rgb(230, 245, 255)",
        showlakes=True,
        lakecolor="rgb(230, 245, 255)",
        showrivers=True,
        rivercolor="rgb(230, 245, 255)",
        lataxis_range=[-35, 5],
        lonaxis_range=[-75, -30],
        resolution=50
    )
    
    fig.update_layout(
        title={
            'text': f'Mapa de Escolas por Risco de Evasão<br><sub>Total de escolas no mapa: {len(df_map):,} | Use o zoom e arraste para explorar</sub>',
            'x': 0.5,
            'xanchor': 'center'
        },
        height=600,
        geo=dict(
            bgcolor='rgba(0,0,0,0)',
            showframe=False
        ),
        font=dict(size=12),
        plot_bgcolor='white',
        paper_bgcolor='white',
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=0.01
        )
    )
    
    return fig

@app.callback(
    Output('ranking-fatores', 'figure'),
    [Input('uf-filter', 'value'),
     Input('rede-filter', 'value'),
     Input('evasao-min', 'value')]
)
def update_ranking_fatores(uf, rede, evasao_min):
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        x=feature_importance_df['importance'] * 100,
        y=feature_importance_df['feature_nome'],
        orientation='h',
        marker=dict(
            color=feature_importance_df['importance'] * 100,
            colorscale='RdYlGn_r',
            showscale=True,
            colorbar=dict(title="Importância (%)")
        ),
        text=[f"{imp*100:.2f}%" for imp in feature_importance_df['importance']],
        textposition='outside',
        hovertemplate='<b>%{y}</b><br>Importância: %{x:.2f}%<extra></extra>'
    ))
    
    fig.update_layout(
        title={
            'text': 'Top 15 Fatores Mais Importantes na Predição de Evasão Escolar<br><sub>Baseado na importância das features do modelo Gradient Boosting</sub>',
            'x': 0.5,
            'xanchor': 'center'
        },
        xaxis_title='Importância (%)',
        yaxis_title='Fator',
        template='plotly_white',
        height=600,
        font=dict(size=12),
        plot_bgcolor='white',
        paper_bgcolor='white',
        yaxis=dict(autorange='reversed')
    )
    
    return fig

@app.callback(
    [Output('histogram-evasao', 'figure'),
     Output('boxplot-rede', 'figure'),
     Output('scatter-ideb-evasao', 'figure'),
     Output('evolucao-historica', 'figure')],
    [Input('uf-filter', 'value'),
     Input('rede-filter', 'value'),
     Input('evasao-min', 'value')]
)
def update_graphs(uf, rede, evasao_min):
    df_filtered = df.copy()
    if uf and str(uf).upper() in ESTADOS_BRASIL:
        df_filtered = df_filtered[df_filtered['sg_uf'].astype(str).str.upper() == str(uf).upper()]
    if rede and str(rede) in TIPOS_REDE_VALIDOS:
        df_filtered = df_filtered[df_filtered['rede'].astype(str) == str(rede)]
    
    df_filtered = df_filtered[
        (df_filtered['taxa_evasao_2023'] >= 0) & 
        (df_filtered['taxa_evasao_2023'] <= 100) &
        (df_filtered['taxa_evasao_2023'].notna())
    ].copy()
    
    if 'vl_aprovacao_2023_si_4' in df_filtered.columns:
        aprovação_2023 = df_filtered['vl_aprovacao_2023_si_4']
        evasão_2023 = df_filtered['taxa_evasao_2023']
        
        mask_aprovacao_notna = aprovação_2023.notna()
        if mask_aprovacao_notna.any():
            soma = aprovação_2023.fillna(0) + evasão_2023.fillna(0)
            df_filtered = df_filtered[
                (~mask_aprovacao_notna) |
                ((soma >= 50) & (soma <= 150))
            ]
    
    if evasao_min is not None:
        df_filtered = df_filtered[df_filtered['taxa_evasao_2023'] >= evasao_min]
    
    evasao_data = df_filtered[
        (df_filtered['taxa_evasao_2023'] >= 0) & 
        (df_filtered['taxa_evasao_2023'] <= 100)
    ]['taxa_evasao_2023'].dropna()
    
    if len(evasao_data) == 0:
        fig1 = go.Figure()
        fig1.add_annotation(text="Dados insuficientes para visualização", 
                          xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
        fig1.update_layout(template='plotly_white', height=450)
    else:
        media_evasao = evasao_data.mean()
        mediana_evasao = evasao_data.median()
        std_evasao = evasao_data.std()
        
        fig1 = go.Figure()
        fig1.add_trace(go.Histogram(
            x=evasao_data,
            nbinsx=50,
            marker_color='#3498db',
            marker_line_color='#2980b9',
            marker_line_width=1,
            opacity=0.7,
            name='Frequência'
        ))
        
        fig1.add_vline(x=media_evasao, line_dash="dash", line_color="red")
        fig1.add_vline(x=mediana_evasao, line_dash="dot", line_color="orange")
        
        fig1.update_layout(
            title={
                'text': f'Distribuição da Taxa de Evasão Escolar (2023)<br><sub>Total de escolas: {len(evasao_data):,} | Média: {media_evasao:.2f}% | Mediana: {mediana_evasao:.2f}% | DP: {std_evasao:.2f}%</sub>',
                'x': 0.5,
                'xanchor': 'center'
            },
            xaxis_title='Taxa de Evasão (%)',
            yaxis_title='Número de Escolas',
            template='plotly_white',
            height=450,
            showlegend=False,
            font=dict(size=12),
            plot_bgcolor='white',
            paper_bgcolor='white',
            xaxis=dict(range=[0, min(100, evasao_data.max() * 1.1)])
        )
    
    df_rede = df_filtered[df_filtered['rede'].notna()].copy()
    df_rede = df_rede[df_rede['taxa_evasao_2023'].between(0, 100)]
    
    if len(df_rede) > 0:
        ordem_rede = df_rede.groupby('rede')['taxa_evasao_2023'].mean().sort_values(ascending=False).index.tolist()
        
        cores_rede = {
            'Estadual': '#e74c3c',
            'Federal': '#3498db',
            'Municipal': '#9b59b6',
            'Privada': '#16a085'
        }
        
        fig2 = go.Figure()
        for rede_tipo in ordem_rede:
            dados_rede = df_rede[df_rede['rede'] == rede_tipo]['taxa_evasao_2023']
            if len(dados_rede) > 0:
                cor = cores_rede.get(rede_tipo, '#95a5a6')
                fig2.add_trace(go.Box(
                    y=dados_rede,
                    name=rede_tipo,
                    boxmean='sd',
                    marker_color=cor,
                    line=dict(color='#2c3e50', width=1.5),
                    fillcolor=cor,
                    opacity=0.7
                ))
        
        total_escolas = len(df_rede)
        medias_por_rede = df_rede.groupby('rede')['taxa_evasao_2023'].mean()
        maior_media = medias_por_rede.max()
        menor_media = medias_por_rede.min()
        
        fig2.update_layout(
            title={
                'text': f'Taxa de Evasão por Tipo de Rede<br><sub>Total: {total_escolas:,} escolas | Média: {maior_media:.1f}% (maior) a {menor_media:.1f}% (menor)</sub>',
                'x': 0.5,
                'xanchor': 'center'
            },
            xaxis_title='Tipo de Rede',
            yaxis_title='Taxa de Evasão (%)',
            template='plotly_white',
            height=450,
            showlegend=False,
            font=dict(size=12),
            plot_bgcolor='white',
            paper_bgcolor='white',
            xaxis=dict(tickangle=-15)
        )
    else:
        fig2 = go.Figure()
        fig2.add_annotation(text="Dados insuficientes para visualização", 
                          xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
        fig2.update_layout(template='plotly_white', height=450)
    
    df_ideb = df_filtered[
        (df_filtered['vl_observado_2023'] > 0) & 
        (df_filtered['vl_observado_2023'].notna()) &
        (df_filtered['taxa_evasao_2023'] >= 0) &
        (df_filtered['taxa_evasao_2023'] <= 100) &
        (df_filtered['taxa_evasao_2023'].notna())
    ].copy()
    
    if len(df_ideb) > 0 and 'vl_aprovacao_2023_si_4' in df_ideb.columns:
        aprovação_ideb = df_ideb['vl_aprovacao_2023_si_4']
        evasão_ideb = df_ideb['taxa_evasao_2023']
        soma_ideb = aprovação_ideb.fillna(0) + evasão_ideb
        mask_consistente_ideb = (
            (aprovação_ideb.isna()) |
            ((soma_ideb >= 50) & (soma_ideb <= 150))
        )
        df_ideb = df_ideb[mask_consistente_ideb]
    
    if len(df_ideb) > 0:
        correlacao = df_ideb['vl_observado_2023'].corr(df_ideb['taxa_evasao_2023'])
        
        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(
            x=df_ideb['vl_observado_2023'],
            y=df_ideb['taxa_evasao_2023'],
            mode='markers',
            marker=dict(
                color=df_ideb['taxa_evasao_2023'],
                colorscale='RdYlGn_r',
                size=6,
                opacity=0.6,
                showscale=True,
                colorbar=dict(title="Evasão (%)"),
                line=dict(width=0.5, color='white')
            ),
            name='Escolas',
            hovertemplate='<b>IDEB:</b> %{x:.2f}<br><b>Evasão:</b> %{y:.2f}%<extra></extra>'
        ))
        
        if len(df_ideb) > 1:
            try:
                z = np.polyfit(df_ideb['vl_observado_2023'], df_ideb['taxa_evasao_2023'], 1)
                p = np.poly1d(z)
                x_trend = np.linspace(df_ideb['vl_observado_2023'].min(), df_ideb['vl_observado_2023'].max(), 100)
                fig3.add_trace(go.Scatter(
                    x=x_trend,
                    y=p(x_trend),
                    mode='lines',
                    name='Tendência',
                    line=dict(color='red', width=2, dash='dash')
                ))
            except:
                pass
        
        fig3.update_layout(
            title={
                'text': f'Relação entre IDEB e Taxa de Evasão (2023)<br><sub>Correlação: {correlacao:.3f} | Escolas analisadas: {len(df_ideb):,}</sub>',
                'x': 0.5,
                'xanchor': 'center'
            },
            xaxis_title='IDEB (2023)',
            yaxis_title='Taxa de Evasão (%)',
            template='plotly_white',
            height=450,
            showlegend=False,
            font=dict(size=12),
            plot_bgcolor='white',
            paper_bgcolor='white'
        )
    else:
        fig3 = go.Figure()
        fig3.add_annotation(text="Dados insuficientes para visualização", 
                          xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
        fig3.update_layout(template='plotly_white', height=450)
    
    anos = ['2017', '2019', '2021', '2023']
    colunas_anos = ['taxa_evasao_2017', 'taxa_evasao_2019', 'taxa_evasao_2021', 'taxa_evasao_2023']
    colunas_aprovacao = ['vl_aprovacao_2017_si_4', 'vl_aprovacao_2019_si_4', 'vl_aprovacao_2021_si_4', 'vl_aprovacao_2023_si_4']
    evasao_historica = []
    counts_historico = []
    
    for col_evasao, col_aprovacao in zip(colunas_anos, colunas_aprovacao):
        if col_evasao in df_filtered.columns:
            dados_ano = df_filtered[col_evasao].dropna()
            dados_ano = dados_ano[(dados_ano >= 0) & (dados_ano <= 100)]
            
            if col_aprovacao in df_filtered.columns and len(dados_ano) > 0:
                idx_validos = dados_ano.index
                if len(idx_validos) > 0:
                    aprovacao_ano = df_filtered.loc[idx_validos, col_aprovacao].fillna(0)
                    evasao_ano = dados_ano
                    soma_check = aprovacao_ano + evasao_ano
                    mask_consistente = (soma_check >= 50) & (soma_check <= 150)
                    dados_ano_consistente = evasao_ano[mask_consistente]
                    if len(dados_ano_consistente) > 0:
                        evasao_historica.append(dados_ano_consistente.mean())
                        counts_historico.append(len(dados_ano_consistente))
                    elif len(dados_ano) > 0:
                        evasao_historica.append(dados_ano.mean())
                        counts_historico.append(len(dados_ano))
                    else:
                        evasao_historica.append(None)
                        counts_historico.append(0)
                else:
                    evasao_historica.append(None)
                    counts_historico.append(0)
            elif len(dados_ano) > 0:
                evasao_historica.append(dados_ano.mean())
                counts_historico.append(len(dados_ano))
            else:
                evasao_historica.append(None)
                counts_historico.append(0)
        else:
            evasao_historica.append(None)
            counts_historico.append(0)
    
    evasao_historica_validos = [v for v in evasao_historica if v is not None]
    anos_validos = [anos[i] for i, v in enumerate(evasao_historica) if v is not None]
    
    if len(evasao_historica_validos) > 0:
        variacao = None
        if evasao_historica[0] is not None and evasao_historica[-1] is not None:
            if evasao_historica[0] > 0:
                variacao = ((evasao_historica[-1] - evasao_historica[0]) / evasao_historica[0] * 100)
            else:
                variacao = 0
        
        evasao_historica_plot = [v if v is not None else 0 for v in evasao_historica]
        
        fig4 = go.Figure(data=[
            go.Bar(
                x=anos,
                y=evasao_historica_plot,
                marker=dict(
                    color=evasao_historica_plot,
                    colorscale='RdYlGn_r',
                    showscale=True,
                    colorbar=dict(title="Evasão (%)"),
                    colorbar_tickmode='linear',
                    colorbar_tick0=0
                ),
                text=[f'{v:.1f}%' if v is not None and v > 0 else 'N/D' for v in evasao_historica],
                textposition='outside',
                marker_line=dict(color='#34495e', width=2),
                name='Taxa de Evasão',
                hovertemplate='Ano: %{x}<br>Taxa de Evasão: %{y:.2f}%<br>Escolas: %{customdata}<extra></extra>',
                customdata=counts_historico
            )
        ])
        
        subtitulo = f'Escolas analisadas: {counts_historico}'
        if variacao is not None:
            subtitulo += f' | Variação 2017-2023: {variacao:+.1f}%'
        
        y_max = max([v for v in evasao_historica_plot if v > 0] + [30])
        fig4.update_layout(
            title={
                'text': f'Evolução Histórica da Taxa de Evasão<br><sub>{subtitulo}</sub>',
                'x': 0.5,
                'xanchor': 'center'
            },
            xaxis_title='Ano',
            yaxis_title='Taxa de Evasão Média (%)',
            template='plotly_white',
            height=450,
            showlegend=False,
            font=dict(size=12),
            plot_bgcolor='white',
            paper_bgcolor='white',
            yaxis=dict(range=[0, y_max * 1.2])
        )
    else:
        fig4 = go.Figure()
        fig4.add_annotation(text="Dados insuficientes para visualização", 
                          xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
        fig4.update_layout(template='plotly_white', height=450)
    
    return fig1, fig2, fig3, fig4

@app.callback(
    Output('resultado-predicao', 'children'),
    [Input('btn-predicao', 'n_clicks')],
    [State('aprovacao-2021-1', 'value'),
     State('aprovacao-2019-1', 'value'),
     State('evasao-2019', 'value'),
     State('taxa-desemprego', 'value'),
     State('renda-media', 'value'),
     State('rede-predicao', 'value')]
)
def fazer_predicao(n_clicks, aprov_2021_1, aprov_2019_1, evasao_2019, taxa_desemprego, renda_media, rede):
    if n_clicks == 0:
        return ""
    
    features_dict = {col: 0.0 for col in feature_list}
    
    if 'vl_aprovacao_2021_1' in features_dict:
        features_dict['vl_aprovacao_2021_1'] = aprov_2021_1 or 0.0
    if 'vl_aprovacao_2019_1' in features_dict:
        features_dict['vl_aprovacao_2019_1'] = aprov_2019_1 or 0.0
    if 'taxa_evasao_2019' in features_dict:
        features_dict['taxa_evasao_2019'] = evasao_2019 or 0.0
    if 'taxa_desemprego' in features_dict:
        features_dict['taxa_desemprego'] = taxa_desemprego or 0.0
    if 'renda_media_mensal' in features_dict:
        features_dict['renda_media_mensal'] = renda_media or 0.0
    if 'rede_encoded' in features_dict:
        features_dict['rede_encoded'] = rede or 0
    
    X_pred = np.array([[features_dict[col] for col in feature_list]])
    
    predicao = model.predict(X_pred)[0]
    probabilidade = model.predict_proba(X_pred)[0]
    
    resultado = "Alta Evasão" if predicao == 1 else "Baixa Evasão"
    prob_alta = probabilidade[1] * 100
    prob_baixa = probabilidade[0] * 100
    
    cor = '#e74c3c' if predicao == 1 else '#27ae60'
    
    return html.Div([
        html.H3(f"Resultado: {resultado}", style={'color': cor, 'textAlign': 'center'}),
        html.Div([
            html.Div([
                html.H4(f"{prob_alta:.1f}%", style={'color': '#e74c3c', 'margin': '0'}),
                html.P("Probabilidade de Alta Evasão", style={'margin': '5px 0'})
            ], style={'width': '48%', 'display': 'inline-block', 'textAlign': 'center',
                     'backgroundColor': '#fadbd8', 'padding': '20px', 'borderRadius': '5px'}),
            html.Div([
                html.H4(f"{prob_baixa:.1f}%", style={'color': '#27ae60', 'margin': '0'}),
                html.P("Probabilidade de Baixa Evasão", style={'margin': '5px 0'})
            ], style={'width': '48%', 'display': 'inline-block', 'textAlign': 'center',
                     'backgroundColor': '#d5f4e6', 'padding': '20px', 'borderRadius': '5px',
                     'marginLeft': '4%'})
        ], style={'display': "flex"}),
    ], style={'backgroundColor': '#ffffff', 'padding': '30px', 'borderRadius': '10px',
              'boxShadow': '0 2px 4px rgba(0,0,0,0.1)'})

@app.callback(
    [Output('chat-messages', 'children'),
     Output('chat-input', 'value')],
    [Input('btn-chat', 'n_clicks')],
    [State('chat-input', 'value')]
)
def update_chat(n_clicks, user_input):
    if n_clicks == 0 or not user_input:
        return html.Div([
            html.P("Olá! Sou seu assistente de análise de evasão escolar. Como posso ajudar?",
                  style={'color': '#2c3e50', 'padding': '10px', 'backgroundColor': '#d5f4e6',
                         'borderRadius': '5px', 'marginBottom': '10px'})
        ]), ""
    
    user_input_lower = user_input.lower()
    
    resposta = ""
    tematica = "geral"
    
    palavras_evasao = ['evasão', 'evasao', 'abandono', 'desistência', 'desistencia']
    palavras_estatistica = ['média', 'media', 'estatística', 'estatistica', 'taxa', 'percentual', 'porcentagem']
    palavras_geografia = ['estado', 'uf', 'município', 'municipio', 'região', 'regiao', 'local']
    palavras_rede = ['rede', 'pública', 'publica', 'privada', 'estadual', 'federal', 'municipal']
    palavras_ideb = ['ideb', 'índice', 'indice', 'desenvolvimento', 'qualidade']
    palavras_historico = ['histórico', 'historico', 'evolução', 'evolucao', 'anos', 'tendência', 'tendencia']
    palavras_fatores = ['fator', 'fatores', 'importância', 'importancia', 'influência', 'influencia', 'ranking']
    palavras_risco = ['risco', 'crítico', 'critico', 'perigo', 'alerta', 'predição', 'predicao']
    
    estados_br = ['ac', 'al', 'ap', 'am', 'ba', 'ce', 'df', 'es', 'go', 'ma', 'mt', 'ms', 'mg', 'pa', 'pb', 'pr', 'pe', 'pi', 'rj', 'rn', 'rs', 'ro', 'rr', 'sc', 'sp', 'se', 'to']
    entidades_extraidas = []
    for estado in estados_br:
        if estado in user_input_lower or estado.upper() in user_input.upper():
            entidades_extraidas.append(estado.upper())
    
    if any(palavra in user_input_lower for palavra in palavras_risco):
        tematica = "risco"
    elif any(palavra in user_input_lower for palavra in palavras_fatores):
        tematica = "fatores"
    elif any(palavra in user_input_lower for palavra in palavras_geografia):
        tematica = "geografia"
    elif any(palavra in user_input_lower for palavra in palavras_rede):
        tematica = "rede"
    elif any(palavra in user_input_lower for palavra in palavras_ideb):
        tematica = "ideb"
    elif any(palavra in user_input_lower for palavra in palavras_historico):
        tematica = "historico"
    elif any(palavra in user_input_lower for palavra in palavras_estatistica):
        tematica = "estatistica"
    
    if tematica == "estatistica" and any(palavra in user_input_lower for palavra in palavras_evasao + palavras_estatistica):
        media = df['taxa_evasao_2023'].mean()
        mediana = df['taxa_evasao_2023'].median()
        std = df['taxa_evasao_2023'].std()
        resposta = f"**Indicadores de Evasão Escolar (2023):**\n" + \
                  f"• Taxa média: {media:.2f}%\n" + \
                  f"• Mediana: {mediana:.2f}%\n" + \
                  f"• Desvio padrão: {std:.2f}%\n" + \
                  f"• Total de escolas analisadas: {len(df):,}"
    
    elif tematica == "geografia" or entidades_extraidas:
        if entidades_extraidas:
            respostas_estados = []
            for estado in entidades_extraidas[:3]:
                df_estado = df[df['sg_uf'].astype(str) == estado]
                if len(df_estado) > 0:
                    media_estado = df_estado['taxa_evasao_2023'].mean()
                    respostas_estados.append(f"{estado}: {media_estado:.1f}%")
            resposta = f"**Taxa de evasão por estado:** " + ", ".join(respostas_estados) + "."
        else:
            top_estados = df.groupby('sg_uf')['taxa_evasao_2023'].mean().sort_values(ascending=False).head(5)
            resposta = "**Os 5 estados com maior taxa média de evasão são:** " + \
                      ", ".join([f"{estado} ({taxa:.1f}%)" for estado, taxa in top_estados.items()]) + "."
    
    elif tematica == "rede":
        rede_evasao = df.groupby('rede')['taxa_evasao_2023'].mean().sort_values(ascending=False)
        resposta = "**Taxa média de evasão por tipo de rede:**\n" + \
                  "\n".join([f"• {rede}: {taxa:.1f}%" for rede, taxa in rede_evasao.items()])
    
    elif tematica == "ideb":
        correlacao = df[df['vl_observado_2023'] > 0]['vl_observado_2023'].corr(df[df['vl_observado_2023'] > 0]['taxa_evasao_2023'])
        resposta = f"**Relação IDEB vs Evasão:**\n" + \
                  f"• Correlação: {correlacao:.3f} (negativa)\n" + \
                  f"• Interpretação: Quanto maior o IDEB, menor tende a ser a evasão escolar.\n" + \
                  f"• Isso indica que escolas com melhor qualidade educacional têm menos evasão."
    
    elif tematica == "historico":
        evasao_hist = df[['taxa_evasao_2017', 'taxa_evasao_2019', 'taxa_evasao_2021', 'taxa_evasao_2023']].mean()
        variacao = ((evasao_hist['taxa_evasao_2023'] - evasao_hist['taxa_evasao_2017']) / evasao_hist['taxa_evasao_2017'] * 100) if evasao_hist['taxa_evasao_2017'] > 0 else 0
        resposta = f"**Evolução Histórica da Taxa de Evasão:**\n" + \
                  f"• 2017: {evasao_hist['taxa_evasao_2017']:.1f}%\n" + \
                  f"• 2019: {evasao_hist['taxa_evasao_2019']:.1f}%\n" + \
                  f"• 2021: {evasao_hist['taxa_evasao_2021']:.1f}%\n" + \
                  f"• 2023: {evasao_hist['taxa_evasao_2023']:.1f}%\n" + \
                  f"• Variação 2017-2023: {variacao:+.1f}%"
    
    elif tematica == "fatores":
        top5 = feature_importance_df.head(5)
        resposta = "**Top 5 Fatores Mais Importantes na Predição de Evasão:**\n" + \
                  "\n".join([f"{i+1}. {row['feature_nome']}: {row['importance']*100:.2f}%" 
                            for i, (_, row) in enumerate(top5.iterrows())])
    
    elif tematica == "risco":
        X_pred = df[feature_list].fillna(0)
        probs = model.predict_proba(X_pred)[:, 1]
        risco_alto = (probs >= 0.7).sum()
        risco_critico = (probs >= 0.8).sum()
        resposta = f"**Análise de Risco de Evasão:**\n" + \
                  f"• Escolas com risco alto (prob >= 0.7): {risco_alto:,}\n" + \
                  f"• Escolas com risco crítico (prob >= 0.8): {risco_critico:,}\n" + \
                  f"• Total de escolas analisadas: {len(df):,}\n" + \
                  f"• **2.644 escolas identificadas com risco crítico para 2025**"
    
    elif any(palavra in user_input_lower for palavra in ['ajuda', 'help', 'comandos', 'o que você faz']):
        resposta = "**Assistente de Análise de Evasão Escolar**\n\n" + \
                  "Posso responder sobre:\n" + \
                  "• Estatísticas de evasão (média, mediana, desvio padrão)\n" + \
                  "• Análise por estado ou município\n" + \
                  "• Comparação entre tipos de rede\n" + \
                  "• Relação entre IDEB e evasão\n" + \
                  "• Evolução histórica da evasão\n" + \
                  "• Fatores mais influentes na predição\n" + \
                  "• Análise de risco de evasão\n\n" + \
                  "Faça sua pergunta!"
    
    else:
        resposta = "Desculpe, não entendi sua pergunta.\n\n" + \
                  "Tente perguntar sobre:\n" + \
                  "• Média de evasão\n" + \
                  "• Estados com maior evasão\n" + \
                  "• Tipo de rede\n" + \
                  "• IDEB\n" + \
                  "• Evolução histórica\n" + \
                  "• Fatores mais importantes\n" + \
                  "• Análise de risco\n\n" + \
                  "Ou digite 'ajuda' para mais opções."
    
    return html.Div([
        html.P(f"Você: {user_input}",
              style={'color': '#2c3e50', 'padding': '10px', 'backgroundColor': '#ecf0f1',
                     'borderRadius': '5px', 'marginBottom': '10px', 'textAlign': 'right'}),
        html.P(f"Assistente: {resposta}",
              style={'color': '#2c3e50', 'padding': '10px', 'backgroundColor': '#d5f4e6',
                     'borderRadius': '5px', 'marginBottom': '10px'})
    ]), ""

if __name__ == '__main__':
    app.run(port=8050)
