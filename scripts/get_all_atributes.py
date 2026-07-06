'''
Este script foca em gerar um dataset denso, contendo as métricas alternativas 
(Volume, Volatilidade, Beta, Dólar) integradas a +85 indicadores técnicos gerados 
automaticamente pela biblioteca 'ta', além de dados macroeconômicos globais e locais.
'''

import yfinance as yf
import pandas as pd
import numpy as np
import ta
from ta.trend import EMAIndicator, SMAIndicator, MACD
from ta.momentum import RSIIndicator
from ta.volatility import BollingerBands
from ta.volume import OnBalanceVolumeIndicator

from bcb import sgs
import os
import warnings

warnings.filterwarnings('ignore')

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
cambio_ticker = "USDBRL=X" # Dólar
sp500_ticker = "^GSPC"     # S&P 500
vix_ticker = "^VIX"        # VIX (Índice do Medo)

start_date = "2018-01-01"
end_date = "2023-12-31"

os.makedirs("alt_data", exist_ok=True)

# =========================================================
# 2. COLETA DE DADOS MACRO LOCAIS (SGS/Bacen)
# =========================================================
print("🌐 Coletando Selic e IPCA (SGS/Bacen)...")
try:
    dados_macro = sgs.get({'SELIC': 11, 'IPCA': 433}, start=start_date)
    dados_macro.index = pd.to_datetime(dados_macro.index)
    dados_macro = dados_macro.sort_index().ffill()
except Exception as e:
    print(f"Erro Macro: {e}")
    dados_macro = pd.DataFrame()

# =========================================================
# 3. COLETA DE PREÇOS E DADOS EXTERNOS
# =========================================================
print("📈 Baixando Preços, Ibovespa, Dólar, S&P 500 e VIX...")
tickers_download = tickers_besst + [benchmark, cambio_ticker, sp500_ticker, vix_ticker]
dados_brutos = yf.download(tickers_download, start=start_date, end=end_date, group_by='ticker')

# Função auxiliar para pegar o fechamento (Adj Close ou Close)
def get_close(ticker_name):
    if 'Adj Close' in dados_brutos[ticker_name].columns:
        return dados_brutos[ticker_name]['Adj Close'].ffill()
    return dados_brutos[ticker_name]['Close'].ffill()

ibov_close = get_close(benchmark)
cambio_close = get_close(cambio_ticker)
sp500_close = get_close(sp500_ticker)
vix_close = get_close(vix_ticker)

# =========================================================
# 4. PROCESSAMENTO POR ATIVO (SUPER FEATURE ENGINEERING)
# =========================================================
for ticker in tickers_besst:
    try:
        if ticker not in dados_brutos.columns.get_level_values(0): 
            continue
        
        df = dados_brutos[ticker].dropna(how='all').copy()
        if df.empty: 
            continue

        # 1. Garantir que as 5 colunas básicas existam e não tenham buracos para o 'ta'
        df['Open'] = df['Open'].ffill()
        df['High'] = df['High'].ffill()
        df['Low'] = df['Low'].ffill()
        df['Close'] = df['Close'].ffill()
        df['Volume'] = df['Volume'].ffill()
        
        if 'Adj Close' not in df.columns: 
            df['Adj Close'] = df['Close']
            
        close = df['Adj Close'].ffill()
        volume = df['Volume']

        # 2. ALINHAMENTO DE CALENDÁRIO GLOBAL
        df['IBOV'] = ibov_close
        df['USDBRL'] = cambio_close
        df['SP500'] = sp500_close
        df['VIX'] = vix_close
        df.ffill(inplace=True) 

        # =====================================================
        # A. O "CHEAT CODE": GERAR +85 INDICADORES TÉCNICOS
        # =====================================================
        df = ta.add_all_ta_features(
            df, 
            open="Open", 
            high="High", 
            low="Low", 
            close="Close", 
            volume="Volume", 
            fillna=True # Isso evita que o inicio do DataFrame fique cheio de NaNs
        )

        # =====================================================
        # B. MANTER SUAS VARIÁVEIS ORIGINAIS (Para não quebrar scripts antigos)
        # =====================================================
        df['EMA10'] = EMAIndicator(close, window=10).ema_indicator()
        df['SMA20'] = SMAIndicator(close, window=20).sma_indicator()
        df['RSI14'] = RSIIndicator(close, window=14).rsi()
        macd = MACD(close, window_slow=26, window_fast=12, window_sign=9)
        df['MACD'] = macd.macd()
        bb = BollingerBands(close, window=20, window_dev=2)
        df['BB_Upper'] = bb.bollinger_hband()
        df['BB_Lower'] = bb.bollinger_lband()

        # =====================================================
        # C. MÉTRICAS ALTERNATIVAS & GLOBAIS
        # =====================================================
        df['VOLUME_CUSTOM'] = volume
        df['VOLATILITY'] = close.pct_change().rolling(window=20).std()
        df['OBV_CUSTOM'] = OnBalanceVolumeIndicator(close=close, volume=volume).on_balance_volume()
        
        # Beta
        ret_ativo_diario = df['Adj Close'].pct_change()
        ret_ibov_diario = df['IBOV'].pct_change()
        df['BETA'] = ret_ativo_diario.rolling(window=60).cov(ret_ibov_diario) / ret_ibov_diario.rolling(window=60).var()

        # Macro Global
        df['RET_SP500'] = df['SP500'].pct_change()
        # VIX já está lá como df['VIX']

        # Macro Local (Selic e IPCA)
        if not dados_macro.empty:
            df = df.join(dados_macro, how='left').ffill()

        # =====================================================
        # D. CÁLCULO DO TARGET
        # =====================================================
        ret_ativo = close.shift(-10) / close - 1
        ret_ibov = df['IBOV'].shift(-10) / df['IBOV'] - 1
        excess_return = ret_ativo - ret_ibov
        df['TARGET'] = (excess_return > excess_return.median()).astype(int)

        # =====================================================
        # E. LIMPEZA E SALVAMENTO
        # =====================================================
        # Removemos colunas auxiliares
        df = df.drop(columns=['IBOV', 'SP500'])
        
        # Dropamos apenas o estritamente necessário para não destruir as datas (Target e Beta)
        df_final = df.dropna(subset=['BETA', 'VOLATILITY', 'TARGET', 'RET_SP500'])
        
        df_final.to_csv(f"data/data_complete/{ticker.replace('.SA','')}_final.csv")
        print(f"✅ {ticker} gerou dataset MONSTRO com {len(df_final.columns)} atributos e {len(df_final)} linhas!")

    except Exception as e:
        print(f"❌ Erro em {ticker}: {e}")

print("\n🚀 Pipeline de 'Super Feature Engineering' concluído!")