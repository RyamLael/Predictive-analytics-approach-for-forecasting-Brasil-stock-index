import yfinance as yf
import pandas as pd
import numpy as np
# --- Novos imports do TA ---
from ta.trend import EMAIndicator, SMAIndicator, MACD
from ta.momentum import RSIIndicator
from ta.volatility import BollingerBands
# ---------------------------
from bcb import sgs
import os

# =========================================================
# 1. CONFIGURAÇÕES E TICKERS (SETOR BESST)
# =========================================================
# Tickers definidos na proposta da equipe [3, 5]
tickers_besst = [
    'ITUB4.SA', 'BPAC11.SA', 'BBDC4.SA',  # Bancos
    'AXIA3.SA', 'CPLE3.SA', 'CMIG4.SA',   # Energia
    'SBSP3.SA', 'CSMG3.SA', 'SAPR11.SA',  # Saneamento
    'BBSE3.SA', 'CXSE3.SA', 'PSSA3.SA',   # Seguros
    'VIVT3.SA', 'TIMS3.SA', 'FIQE3.SA'    # Telecom
]

benchmark = "^BVSP" # Ibovespa [6, 7]
# Período conforme o artigo (incluindo 2018 para aquecimento de indicadores) [8]
start_date = "2018-01-01"
end_date = "2023-12-31"

os.makedirs("data_besst", exist_ok=True)

# =========================================================
# 2. COLETA DE DADOS MACRO (EXTENSÃO DA EQUIPE)
# =========================================================
print("🌐 Coletando Selic e IPCA (SGS/Bacen)...")
try:
    # Selic (11) e IPCA (433) conforme o código sugerido [9]
    dados_macro = sgs.get({'SELIC': 11, 'IPCA': 433}, start=start_date)
    dados_macro.index = pd.to_datetime(dados_macro.index)
    # Técnica LOCF para alinhar IPCA mensal com dias úteis [10, 11]
    dados_macro = dados_macro.sort_index().ffill()
except Exception as e:
    print(f"Erro Macro: {e}")
    dados_macro = pd.DataFrame()

# =========================================================
# 3. COLETA DE PREÇOS E BENCHMARK
# =========================================================
print("📈 Baixando Preços e Ibovespa...")
dados_brutos = yf.download(tickers_besst + [benchmark], start=start_date, end=end_date, group_by='ticker')

# Tenta pegar 'Adj Close', se não existir, usa 'Close'
if 'Adj Close' in dados_brutos[benchmark].columns:
    ibov_close = dados_brutos[benchmark]['Adj Close'].ffill()
else:
    ibov_close = dados_brutos[benchmark]['Close'].ffill()

# =========================================================
# 4. PROCESSAMENTO POR ATIVO (MÉTODO HU & SHEN, 2026)
# =========================================================
for ticker in tickers_besst:
    try:
        # CORREÇÃO: Verifica o ticker no nível 0 (nível dos nomes dos ativos)
        if ticker not in dados_brutos.columns.get_level_values(0): 
            continue
        
        df = dados_brutos[ticker].dropna(how='all').copy()
        if df.empty: 
            continue

        # Garante coluna Adj Close para os 6 indicadores técnicos
        if 'Adj Close' not in df.columns: df['Adj Close'] = df['Close']
        close = df['Adj Close'].ffill()

        # A. INDICADORES TÉCNICOS (Obrigatórios do Artigo)
        df['EMA10'] = EMAIndicator(close, window=10).ema_indicator()
        df['SMA20'] = SMAIndicator(close, window=20).sma_indicator()
        df['RSI14'] = RSIIndicator(close, window=14).rsi()
        
        macd = MACD(close, window_slow=26, window_fast=12, window_sign=9)
        df['MACD'] = macd.macd()
        
        bb = BollingerBands(close, window=20, window_dev=2)
        df['BB_Upper'] = bb.bollinger_hband()
        df['BB_Lower'] = bb.bollinger_lband()

        # B. INDICADORES FUNDAMENTAIS (Obrigatórios do Artigo)
        # Extraímos os fundamentos TTM (Trailing Twelve Months) via yfinance
        stk = yf.Ticker(ticker)
        info = stk.info
        df['EPS'] = info.get('trailingEps', np.nan)
        df['PE'] = info.get('trailingPE', np.nan)
        df['NET_PROFIT_MARGIN'] = info.get('netProfitMargins', np.nan)
        df['ROA'] = info.get('returnOnAssets', np.nan)
        df['DIV_YIELD'] = info.get('dividendYield', np.nan)

        # C. INTEGRAÇÃO MACRO (Selic e IPCA)
        if not dados_macro.empty:
            df = df.join(dados_macro, how='left').ffill()

        # D. CÁLCULO DO TARGET (Retorno Excedente de 10 Dias - Eq. 9)
        # Comparamos o retorno do ativo contra o benchmark (Ibov)
        ret_ativo = close.shift(-10) / close - 1
        ret_ibov = ibov_close.shift(-10) / ibov_close - 1
        
        excess_return = ret_ativo - ret_ibov
        # Threshold de 50% (mediana) conforme metodologia do artigo [8]
        df['TARGET'] = (excess_return > excess_return.median()).astype(int)

        # E. SALVAMENTO
        df.dropna(subset=['EMA10', 'TARGET']).to_csv(f"data/data_besst/{ticker.replace('.SA','')}_final.csv")
        print(f"✅ {ticker} processado com sucesso.")

    except Exception as e:
        print(f"❌ Erro em {ticker}: {e}")

print("\n🚀 Pipeline de dados concluído conforme o framework DL-LSTM.")