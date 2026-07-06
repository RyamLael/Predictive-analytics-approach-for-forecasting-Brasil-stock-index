import os
import time
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import tensorflow as tf

# Silencia os avisos e erros de C++ do TensorFlow
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' 

# ==============================================================================
# 0. TRAVANDO A ALEATORIEDADE (RANDOM SEED)
# ==============================================================================
SEED = 42
os.environ['PYTHONHASHSEED'] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.regularizers import l2
from tensorflow.keras.callbacks import EarlyStopping

# ==============================================================================
# 1. CONFIGURAÇÃO UNIVERSAL DE HARDWARE (CPU / GPU)
# ==============================================================================
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"✅ Aceleração de Hardware (GPU) ativada! Quantidade: {len(gpus)}")
    except RuntimeError as e:
        print(f"⚠️ Erro ao configurar GPU: {e}")
else:
    print("💻 Treino a ser realizado na CPU (Modo Universal Ativado).")

# ==============================================================================
# 2. DEFINIÇÃO DO MODELO (Arquitetura Intacta - Hu & Shen 2026)
# ==============================================================================
def criar_modelo_dl_lstm(input_shape):
    """Cria o modelo Dual-Layer LSTM seguindo a Seção 3.2 do artigo."""
    model = Sequential([
        LSTM(50, input_shape=input_shape, return_sequences=True, 
             activation='relu', kernel_regularizer=l2(0.01)),
        Dropout(0.2),
        
        LSTM(50, activation='relu', kernel_regularizer=l2(0.01)),
        Dropout(0.2),
        
        Dense(1, activation='sigmoid', kernel_regularizer=l2(0.01))
    ])

    optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
    model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy'])
    return model

# ==============================================================================
# 3. FUNÇÃO PARA CRIAR SEQUÊNCIAS 3D
# ==============================================================================
def criar_sequencias(X_data, y_data, time_steps):
    """Gera as matrizes 3D necessárias para a entrada do LSTM."""
    X, y = [], []
    for i in range(len(X_data) - time_steps):
        X.append(X_data.iloc[i : i + time_steps].values)
        y.append(y_data.iloc[i + time_steps])
    return np.array(X), np.array(y)

# ==============================================================================
# 4. CONFIGURAÇÃO DO LOTE DE EMPRESAS E DIRETÓRIOS
# ==============================================================================
lista_empresas = [
    "ITUB4", "BBAS3", "BBDC4", "BPAC11", "SANB11", 
    "TAEE11", "TRPL4", "ALUP11", "EGIE3", "CMIG4",
    "BBSE3", "PSSA3", "CXSE3", "VIVT3", "TIMS3"
]

features = [
    'EMA10', 'RSI14', 'MACD', 'BB_Upper', 'BB_Lower', 
    'VOLATILITY', 'OBV', 'USDBRL', 'BETA', 
    'SELIC', 'IPCA'
]

pasta_saida = "data/processed"
os.makedirs(pasta_saida, exist_ok=True)

# Dicionário para guardar o resumo estatístico de todas as empresas no final
resumo_global = {}

# Hiperparâmetros da Janela Deslizante (Fixos para o setor)
janela_treino = 500  # ~2 anos de dados históricos para estudar
janela_gap = 10      # ~2 semanas de isolamento (evita lookahead bias)
janela_teste = 21    # ~1 mês de dados para testar o modelo real
passo_avanco = 21    # Avança de mês em mês (janela deslizante)
time_steps = 10      # Janela interna de lookback do LSTM

print(f"\n📋 Pipeline configurada para processar {len(lista_empresas)} empresas em lote!")
print("🚀 Iniciando Framework de Validação por Janelas Deslizantes...")

# ==============================================================================
# 5. LOOP DE PROCESSAMENTO EM LOTE
# ==============================================================================
for ticker in lista_empresas:
    caminho_arquivo = f"alt_data/{ticker}_final.csv"
    
    if not os.path.exists(caminho_arquivo):
        print(f"⚠️ Arquivo para {ticker} não encontrado em 'alt_data/'. Pulando...")
        continue
        
    print("\n" + "="*80)
    print(f"🏢 INICIANDO PROCESSAMENTO DA EMPRESA: {ticker}")
    print("="*80)
    
    df = pd.read_csv(caminho_arquivo, index_col='Date', parse_dates=True)
    
    total_linhas = len(df)
    historico_acuracias = []
    lista_todas_predicoes = [] 
    ponteiro_inicio = 0
    iteracao = 1
    
    tempo_inicio = time.time()
    
    while (ponteiro_inicio + janela_treino + janela_gap + janela_teste) <= total_linhas:
        
        # Definição matemática dos índices de corte de cada bloco
        fim_treino = ponteiro_inicio + janela_treino
        inicio_teste = fim_treino + janela_gap
        fim_teste = inicio_teste + janela_teste
        
        # Fatiamento dos dados cronológicos
        df_treino_bruto = df.iloc[ponteiro_inicio : fim_treino]
        df_teste_bruto = df.iloc[inicio_teste : fim_teste]
        
        # Separação de 15% do bloco de treino para Validação interna (Early Stopping)
        tamanho_treino_efetivo = int(len(df_treino_bruto) * 0.85)
        df_treino_real = df_treino_bruto.iloc[:tamanho_treino_efetivo]
        df_validacao = df_treino_bruto.iloc[tamanho_treino_efetivo:]
        
        # Normalização isolada por bloco (Prevenção de Data Leakage)
        scaler = StandardScaler()
        X_train_scaled = pd.DataFrame(scaler.fit_transform(df_treino_real[features]), columns=features)
        X_val_scaled = pd.DataFrame(scaler.transform(df_validacao[features]), columns=features)
        X_test_scaled = pd.DataFrame(scaler.transform(df_teste_bruto[features]), columns=features)
        
        # 🛠️ CORREÇÃO ACADÊMICA: Cálculo da mediana estritamente dentro da subjanela de treino
        limiar_mediana = df_treino_real['excess_return'].median()
        
        # Binarização dinâmica baseada no passado daquela rodada específica (Sem Lookahead Bias)
        y_train_binario = (df_treino_real['excess_return'] > limiar_mediana).astype(int)
        y_val_binario = (df_validacao['excess_return'] > limiar_mediana).astype(int)
        y_test_binario = (df_teste_bruto['excess_return'] > limiar_mediana).astype(int)
        
        # Montagem das estruturas de sequências 3D usando os alvos purgados
        X_train, y_train = criar_sequencias(X_train_scaled, y_train_binario, time_steps)
        X_val, y_val = criar_sequencias(X_val_scaled, y_val_binario, time_steps)
        X_test, y_test = criar_sequencias(X_test_scaled, y_test_binario, time_steps)
        
        if len(X_test) == 0:
            ponteiro_inicio += passo_avanco
            continue
            
        # Inicialização e treinamento de uma nova instância do modelo
        modelo = criar_modelo_dl_lstm(input_shape=(time_steps, len(features)))
        early_stop = EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True)
        
        modelo.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=150,
            batch_size=32,
            callbacks=[early_stop],
            verbose=0  
        )
        
        # Avaliação final contra o bloco invisível de Teste deste mês
        loss, accuracy = modelo.evaluate(X_test, y_test, verbose=0)
        historico_acuracias.append(accuracy)
        
        # Geração dos dados de predição detalhados
        predicoes_prob = modelo.predict(X_test, verbose=0).flatten()
        predicoes_binarias = (predicoes_prob >= 0.5).astype(int)
        
        # Alinha as datas de teste descontando o lookback temporal
        datas_teste = df_teste_bruto.index[time_steps:]
        df_rodada = pd.DataFrame({
            'Real_Target': y_test,
            'Pred_Probabilidade': predicoes_prob,
            'Pred_Binaria': predicoes_binarias,
            'Rodada': iteracao
        }, index=datas_teste)
        
        lista_todas_predicoes.append(df_rodada)
        ponteiro_inicio += passo_avanco
        iteracao += 1
    
    # --- SALVAMENTO E FINALIZAÇÃO INDIVIDUAL POR ATIVO ---
    tempo_fim = time.time()
    
    df_resultados_completos = pd.concat(lista_todas_predicoes)
    nome_arquivo_saida = f"{pasta_saida}/{ticker}_resultados_pipeline.csv"
    df_resultados_completos.to_csv(nome_arquivo_saida)
    
    acuracia_media = np.mean(historico_acuracias)
    desvio_padrao = np.std(historico_acuracias)
    acuracia_maxima = np.max(historico_acuracias)
    acuracia_minima = np.min(historico_acuracias)
    
    # Alimenta o dicionário global para montagem do relatório final do setor
    resumo_global[ticker] = {
        'Média (%)': acuracia_media * 100,
        'Desvio Padrão (%)': desvio_padrao * 100,
        'Máxima (%)': acuracia_maxima * 100,
        'Mínima (%)': acuracia_minima * 100
    }
    
    print(f"📊 {ticker} concluído em {tempo_fim - tempo_inicio:.1f}s | Acurácia Média: {acuracia_media * 100:.2f}%")
    print(f"💾 Arquivo processado salvo em: '{nome_arquivo_saida}'")
    
    # Gerar e salvar o gráfico individual de consistência (Modo Não-Bloqueante)
    plt.figure(figsize=(11, 4))
    plt.plot(range(1, len(historico_acuracias) + 1), [a * 100 for a in historico_acuracias], marker='o', color='#1f77b4')
    plt.axhline(y=50, color='r', linestyle=':', label='Aleatório (50%)')
    plt.axhline(y=acuracia_media*100, color='g', linestyle='-', label=f'Média ({acuracia_media*100:.1f}%)')
    plt.title(f'Consistência Histórica - {ticker} (Janela Deslizante)')
    plt.xlabel('Nº da Rodada')
    plt.ylabel('Acurácia (%)')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(loc='upper right')
    plt.tight_layout()
    plt.savefig(f'{ticker}_sliding_window_performance.png', dpi=300)
    plt.close() 

# ==============================================================================
# 6. ENCERRAMENTO GLOBAL DA PIPELINE E EXIBIÇÃO DO RANKING
# ==============================================================================
print("\n" + "🏁"*30)
print("🎯 PIPELINE EM LOTE FINALIZADA CONFORME HU & SHEN (2026)")
print("🏁"*30)

print(f"\n💾 Todos os arquivos CSV individuais foram salvos em: '{pasta_saida}/'")
print(f"📉 Todos os gráficos de consistência (*.png) foram gerados com sucesso na raiz.")

# Montagem estruturada do ranking geral do setor
df_resumo_setor = pd.DataFrame(resumo_global).T
df_resumo_setor = df_resumo_setor.sort_values(by='Média (%)', ascending=False)

print("\n🏆 RANKING DE PERFORMANCE DOS MODELOS NO SETOR (Ordenado por Média):")
print("-" * 75)
print(df_resumo_setor.round(2).to_string())
print("-" * 75)