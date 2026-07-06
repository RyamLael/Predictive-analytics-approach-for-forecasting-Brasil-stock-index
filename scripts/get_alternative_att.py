'''
Este script foca em substituir os 5 atributos faltantes 
por novos 5 atributos alternativos e integrar Selic e IPCA corretamente.
'''

import yfinance as yf
import pandas as pd
import numpy as np
from ta.trend import EMAIndicator, SMAIndicator, MACD
from ta.momentum import RSIIndicator
from ta.volatility import BollingerBands
from ta.volume import OnBalanceVolumeIndicator

from bcb import sgs
import os

# =========================================================
# 1. CONFIGURAÇÕES E TICKERS (SETOR BESST)
# =========================================================
tickers_besst = [
    'ITUB4.SA', 'BPAC11.SA', 'BBDC4.SA',  # Bancos
    'AXIA3.SA', 'CPLE3.SA', 'CMIG4.SA',   # Energia
    'SBSP3.SA', 'CSMG3.SA', 'SAPR11.SA',  # Saneamento
    'BBSE3.SA', 'CXSE3.SA', 'PSSA3.SA',   # Seguros
    'VIVT3.SA', 'TIMS3.SA', 'FIQE3.SA'    # Telecom
]

benchmark = "^BVSP" # Ibovespa
cambio_ticker = "USDBRL=X" # <-- Ticker do Dólar

start_date = "2018-01-01"
end_date = "2023-12-31"

os.makedirs("alt_data", exist_ok=True)

# =========================================================
# 2. COLETA DE DADOS MACRO (SGS/Bacen)
# =========================================================
print("🌐 Coletando Selic e IPCA (SGS/Bacen)...")
try:
    dados_macro = sgs.get({'SELIC': 11, 'IPCA': 433}, start=start_date)
    dados_macro.index = pd.to_datetime(dados_macro.index)
    
    # MÁGICA 1: Remove o fuso horário do Banco Central
    if dados_macro.index.tz is not None:
        dados_macro.index = dados_macro.index.tz_localize(None)
        
    dados_macro = dados_macro.sort_index().ffill()
    print(f"✅ Macro coletado com sucesso! Colunas encontradas: {list(dados_macro.columns)}")
except Exception as e:
    print(f"❌ Erro Macro: {e}")
    dados_macro = pd.DataFrame()

# =========================================================
# 3. COLETA DE PREÇOS, BENCHMARK E CÂMBIO
# =========================================================
print("📈 Baixando Preços, Ibovespa e Dólar...")
# Baixamos os ativos + ibov + dolar de uma vez
tickers_download = tickers_besst + [benchmark, cambio_ticker]
dados_brutos = yf.download(tickers_download, start=start_date, end=end_date, group_by='ticker')

# Processando o Ibovespa
if 'Adj Close' in dados_brutos[benchmark].columns:
    ibov_close = dados_brutos[benchmark]['Adj Close'].ffill()
else:
    ibov_close = dados_brutos[benchmark]['Close'].ffill()

# Processando o Dólar (Câmbio)
if 'Adj Close' in dados_brutos[cambio_ticker].columns:
    cambio_close = dados_brutos[cambio_ticker]['Adj Close'].ffill()
else:
    cambio_close = dados_brutos[cambio_ticker]['Close'].ffill()

# =========================================================
# 4. PROCESSAMENTO POR ATIVO (CORRIGIDO PARA CALENDÁRIO)
# =========================================================
for ticker in tickers_besst:
    try:
        if ticker not in dados_brutos.columns.get_level_values(0): 
            continue
        
        # 1. Pegamos apenas os dias em que a ação especificamente foi negociada
        df = dados_brutos[ticker].dropna(how='all').copy()
        if df.empty: 
            continue

        if 'Adj Close' not in df.columns: df['Adj Close'] = df['Close']
        close = df['Adj Close'].ffill()
        volume = df['Volume'].ffill()

        # 2. ALINHAMENTO DE CALENDÁRIO MÁGICO
        # Trazemos o Ibov e o Dólar para dentro do DataFrame da ação. 
        df['IBOV'] = ibov_close
        df['USDBRL'] = cambio_close
        df.ffill(inplace=True) # Preenche feriados vazios com o preço do dia anterior

        # A. INDICADORES TÉCNICOS
        df['EMA10'] = EMAIndicator(close, window=10).ema_indicator()
        df['SMA20'] = SMAIndicator(close, window=20).sma_indicator()
        df['RSI14'] = RSIIndicator(close, window=14).rsi()
        macd = MACD(close, window_slow=26, window_fast=12, window_sign=9)
        df['MACD'] = macd.macd()
        bb = BollingerBands(close, window=20, window_dev=2)
        df['BB_Upper'] = bb.bollinger_hband()
        df['BB_Lower'] = bb.bollinger_lband()

        # B. MÉTRICAS ALTERNATIVAS
        df['VOLUME'] = volume
        df['VOLATILITY'] = close.pct_change().rolling(window=20).std()
        df['OBV'] = OnBalanceVolumeIndicator(close=close, volume=volume).on_balance_volume()
        
        # Beta Corrigido: Usando os dados já perfeitamente alinhados dentro de 'df'
        ret_ativo_diario = df['Adj Close'].pct_change()
        ret_ibov_diario = df['IBOV'].pct_change()
        covariancia = ret_ativo_diario.rolling(window=60).cov(ret_ibov_diario)
        variancia_ibov = ret_ibov_diario.rolling(window=60).var()
        df['BETA'] = covariancia / variancia_ibov

        # C. INTEGRAÇÃO MACRO (CORRIGIDA COM REMOÇÃO DE FUSO HORÁRIO)
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)
            
        if not dados_macro.empty:
            df = df.join(dados_macro, how='left')
            # Garante que os finais de semana/feriados herdam a taxa do dia útil anterior
            df[['SELIC', 'IPCA']] = df[['SELIC', 'IPCA']].ffill() 
        else:
            print(f"⚠️ Aviso: dados_macro vazio. Não foi possível adicionar Selic/IPCA em {ticker}.")

        # D. CÁLCULO DO TARGET
        ret_ativo = close.shift(-10) / close - 1
        ret_ibov = df['IBOV'].shift(-10) / df['IBOV'] - 1
        
        excess_return = ret_ativo - ret_ibov
        df['TARGET'] = (excess_return > excess_return.median()).astype(int)

        # E. SALVAMENTO E LIMPEZA
        # Removemos as colunas auxiliares que usamos só para cálculo
        df = df.drop(columns=['IBOV'])
        
        # Limpamos os NaNs iniciais (aquecimento do Beta de 60 dias e shift de 10 do Target)
        df_final = df.dropna(subset=['EMA10', 'BETA', 'VOLATILITY', 'TARGET', 'SELIC', 'IPCA'])
        
        df_final.to_csv(f"data/alt_data/{ticker.replace('.SA','')}_final.csv")
        print(f"✅ {ticker} processado com sucesso. (Linhas: {len(df_final)})")

    except Exception as e:
        print(f"❌ Erro em {ticker}: {e}")

print("\n🚀 Pipeline de dados concluído com as novas métricas alternativas e Macro!")