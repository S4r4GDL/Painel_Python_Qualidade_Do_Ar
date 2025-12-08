# Nome do arquivo: dashboard/views.py

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import io
import base64
from django.shortcuts import render
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import kagglehub
from kagglehub import KaggleDatasetAdapter

# Variáveis globais para "cache" simples em memória
global_df = None
global_model = None
global_metrics = None


def get_graph():
    """Converte o gráfico atual do Matplotlib para uma string base64"""
    buffer = io.BytesIO()
    plt.savefig(buffer, format='png', bbox_inches='tight')
    buffer.seek(0)
    image_png = buffer.getvalue()
    buffer.close()
    graphic = base64.b64encode(image_png)
    graphic = graphic.decode('utf-8')
    plt.close()
    return graphic


def load_and_train():
    """Carrega dados e treina o modelo apenas se necessário"""
    global global_df, global_model, global_metrics

    if global_model is None:
        try:
            # Carrega dados
            file_path = "globalAirQuality.csv"
            df = kagglehub.dataset_load(
                KaggleDatasetAdapter.PANDAS,
                "smeet888/global-air-quality-data15-days-hourly-50-cities",
                file_path
            )
            df = df.drop_duplicates()
            global_df = df

            # Treina Modelo
            features = ['pm25', 'pm10', 'no2', 'so2', 'o3', 'co', 'temperature', 'humidity', 'wind_speed']
            target = 'aqi'

            valid_features = [f for f in features if f in df.columns]

            X = df[valid_features]
            y = df[target]

            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

            rf_model = RandomForestRegressor(n_estimators=50, random_state=42)
            rf_model.fit(X_train, y_train)

            y_pred = rf_model.predict(X_test)

            global_model = rf_model
            global_metrics = {
                'mae': round(mean_absolute_error(y_test, y_pred), 2),
                'r2': round(r2_score(y_test, y_pred), 4),
                'r2_train': round(r2_score(y_train, rf_model.predict(X_train)), 4)
            }
        except Exception as e:
            print(f"Erro no treinamento: {e}")
            return None, None, None

    return global_df, global_model, global_metrics


def home(request):
    df, model, metrics = load_and_train()

    context = {}
    simulation_result = None

    # --- LÓGICA DE SIMULAÇÃO (POST) ---
    if request.method == 'POST' and model:
        try:
            # Pega os dados do formulário
            input_data = {
                'pm25': float(request.POST.get('pm25', 0)),
                'pm10': float(request.POST.get('pm10', 0)),
                'no2': float(request.POST.get('no2', 0)),
                'so2': float(request.POST.get('so2', 0)),
                'o3': float(request.POST.get('o3', 0)),
                'co': float(request.POST.get('co', 0)),
                'temperature': float(request.POST.get('temperature', 0)),
                'humidity': float(request.POST.get('humidity', 0)),
                'wind_speed': float(request.POST.get('wind_speed', 0)),
            }

            input_df = pd.DataFrame([input_data])
            prediction = model.predict(input_df)[0]
            aqi_val = int(prediction)

            # Lógica completa de classificação (US EPA)
            if aqi_val <= 50:
                status = 'Bom'
                alert_class = 'good'
            elif aqi_val <= 100:
                status = 'Moderado'
                alert_class = 'moderate'
            elif aqi_val <= 150:
                status = 'Inadequado'
                alert_class = 'sensitive'
            elif aqi_val <= 200:
                status = 'Insalubre'
                alert_class = 'unhealthy'
            elif aqi_val <= 300:
                status = 'Muito Insalubre'
                alert_class = 'very-unhealthy'
            else:
                status = 'Perigoso'
                alert_class = 'hazardous'

            simulation_result = {
                'inputs': input_data,
                'predicted_aqi': aqi_val,
                'status': status,
                'alert_class': alert_class
            }
        except Exception as e:
            context['error'] = f"Erro na simulação: {str(e)}"

    # --- GERAÇÃO DE VISUALIZAÇÕES ---
    if df is not None:
        # KPIS
        kpis = {
            'total_registros': df.shape[0],
            'cidades_unicas': df['city'].nunique(),
            'pior_aqi': df['aqi'].max(),
            'cidade_pior_aqi': df.loc[df.aqi.idxmax()].city if not df.empty else "N/A",
            'melhor_aqi': df['aqi'].min(),
        }

        # Gráfico 1: Distribuição
        plt.figure(figsize=(10, 4))
        sns.histplot(df['aqi'], kde=True, color='skyblue')
        plt.title('Distribuição Global do AQI')
        graph_dist = get_graph()

        # --- LÓGICA DE RANKING E TABELA ---
        city_stats = df.groupby('city')['aqi'].agg(['mean', 'count']).sort_values(by='mean', ascending=False)

        # Gráfico 2: Top 10 Mais Poluídas
        plt.figure(figsize=(10, 5))
        top10 = city_stats['mean'].head(10)
        sns.barplot(x=top10.values, y=top10.index, hue=top10.index, palette='magma', legend=False)
        plt.title('Top 10 Cidades Mais Poluídas (Médias)')
        graph_top10 = get_graph()

        # Gráfico 3: Top 10 Menos Poluídas
        plt.figure(figsize=(10, 5))
        bottom10 = city_stats['mean'].sort_values(ascending=True).head(10)
        sns.barplot(x=bottom10.values, y=bottom10.index, hue=bottom10.index, palette='Greens_r', legend=False)
        plt.title('Top 10 Cidades Menos Poluídas (Melhor Ar)')
        graph_bottom10 = get_graph()

        # Lista com Todas as Cidades
        all_cities_data = []
        for i, (city, row) in enumerate(city_stats.iterrows()):
            all_cities_data.append({
                'rank': i + 1,
                'city': city,
                'aqi': round(row['mean'], 2),
                'count': int(row['count'])
            })

        plt.figure(figsize=(8, 6))
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        corr_matrix = df[numeric_cols].corr()
        sns.heatmap(corr_matrix[['aqi']].sort_values(by='aqi', ascending=False),
                    annot=True, cmap='coolwarm', vmin=-1, vmax=1)
        plt.title('Correlação das Variáveis com o AQI')
        graph_corr = get_graph()

        def classify_aqi_level(aqi):
            if aqi <= 50:
                return 'Bom'
            elif aqi <= 100:
                return 'Moderado'
            elif aqi <= 150:
                return 'Inadequado'
            elif aqi <= 200:
                return 'Insalubre'
            elif aqi <= 300:
                return 'Muito Insalubre'
            else:
                return 'Perigoso'

        df_counts = df.copy()
        df_counts['nivel'] = df_counts['aqi'].apply(classify_aqi_level)

        order_levels = ['Bom', 'Moderado', 'Inadequado', 'Insalubre', 'Muito Insalubre', 'Perigoso']
        palette_levels = {
            'Bom': '#28a745',
            'Moderado': '#ffc107',
            'Inadequado': '#fd7e14',
            'Insalubre': '#dc3545',
            'Muito Insalubre': '#6f42c1',
            'Perigoso': '#790000'
        }

        plt.figure(figsize=(10, 5))
        ax = sns.countplot(x='nivel', data=df_counts, order=order_levels, hue='nivel', palette=palette_levels,
                           legend=False)
        plt.title('Total de Leituras por Categoria de Qualidade do Ar')
        plt.xlabel('Categoria')
        plt.ylabel('Quantidade de Registros')

        for p in ax.patches:
            height = p.get_height()
            if not np.isnan(height):  # Verifica se há barra para evitar erro
                ax.annotate(f'{int(height)}', (p.get_x() + p.get_width() / 2., height),
                            ha='center', va='bottom', fontsize=10, color='black')

        graph_counts = get_graph()

        context.update({
            'kpis': kpis,
            'graph_dist': graph_dist,
            'graph_top10': graph_top10,
            'graph_bottom10': graph_bottom10,
            'all_cities_data': all_cities_data,
            'graph_corr': graph_corr,
            'graph_counts': graph_counts,
            'model_metrics': metrics,
            'simulation_result': simulation_result
        })

    return render(request, 'dashboard/index.html', context)