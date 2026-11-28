"""
Quality & Valuation Stock Screener
Score 0-100 = Calidad (15 puntos de Phil Fisher) + Salud financiera + Valuación.

Uso:
  python screener.py universe                 -> universe.json (lista de tickers)
  python screener.py scan --shard 0 --shards 10  -> shards/shard_0.json
  python screener.py merge                    -> site/ (web) + screener_results.csv
  python screener.py                          -> todo seguido (uso local)

Universo (variable UNIVERSE): "sec" (todas las cotizadas en EE. UU. según la SEC,
por defecto), "sp500" o "curated" (solo DEFAULT_TICKERS).
"""
import os
import re
import sys
import glob
import json
import time
import argparse
import datetime as dt
from concurrent.futures import ThreadPoolExecutor
from io import StringIO
from typing import Dict, Any, List, Optional, Tuple

import requests
import pandas as pd
import yfinance as yf

# ==============================================================================
# CONFIGURACIÓN DE GATES Y PESOS (TOTAL = 100 PUNTOS)
# ==============================================================================
CONFIG = {
    # Scorecard: Calidad Fisher 40 + Valuación Buffett 30 + Parámetros financieros 30
    "weights": {
        "quality_fisher": 40.0,
        "valuation": 30.0,
        "financial_gates": 30.0,
    },
    "pass_score": 80.0,
    "tiebreak_band": (78.0, 82.0),   # aquí deciden las revisiones de EPS (90 días)
    "downside_eps_growth": -0.07,     # caso bajista: EPS FY+1 -7%
    "earnings_window_days": 30,       # resultados en <= 30 días -> provisional
    # Tramos de los gates: (límite, puntos). Para "lower" se busca el primer límite
    # >= valor; para "higher" el primer límite <= valor. 6/4/2/0 por gate.
    "tiers": {
        # --- Estándar ---
        "fwd_pe":      ("lower",  [(15, 6), (20, 4), (30, 2)]),
        "peg":         ("lower",  [(1.0, 6), (1.5, 4), (2.0, 2)]),
        "eps_cagr":    ("higher", [(0.15, 6), (0.10, 4), (0.05, 2)]),
        "fcf_yield":   ("higher", [(0.05, 6), (0.03, 4), (0.015, 2)]),
        "roic":        ("higher", [(0.20, 6), (0.15, 4), (0.10, 2)]),
        # --- Banco ---
        "rotce":       ("higher", [(0.15, 6), (0.12, 4), (0.09, 2)]),
        # --- Aseguradora ---
        "roe_ins":     ("higher", [(0.15, 6), (0.12, 4), (0.09, 2)]),
        "bvps_cagr":   ("higher", [(0.12, 6), (0.08, 4), (0.05, 2)]),
        # --- Telecos / utilities (sustituye al ROIC) ---
        "fcf_ev":      ("higher", [(0.08, 6), (0.05, 4), (0.03, 2)]),
        # --- REIT (FFO como aproximación al AFFO) ---
        "p_ffo":       ("lower",  [(13, 6), (16, 4), (20, 2)]),
        "p_ffo_g":     ("lower",  [(2.0, 6), (3.5, 4), (5.0, 2)]),
        "ffo_cagr":    ("higher", [(0.08, 6), (0.05, 4), (0.03, 2)]),
        "ffo_payout":  ("lower",  [(0.70, 6), (0.80, 4), (0.90, 2)]),
        "nd_ebitda":   ("lower",  [(5.0, 6), (6.0, 4), (7.0, 2)]),
        # --- Sub-puntuaciones de valuación (escala 0-6, luego se pondera) ---
        "ev_ebit":     ("lower",  [(12, 6), (18, 4), (25, 2)]),
        "p_tbv":       ("lower",  [(1.5, 6), (2.5, 4), (3.5, 2)]),
        "p_b_ins":     ("lower",  [(1.5, 6), (2.0, 4), (3.0, 2)]),
        "ev_ebitda":   ("lower",  [(14, 6), (18, 4), (22, 2)]),
    },
    "roic_below_wacc_cap": 2,         # gate de rentabilidad máx. 2/6 si media 3a < WACC
    "value_trap_pe": 10.0,            # P/E fwd < 10 con EPS guiado negativo -> 0
    "max_fwd_growth": 1.00,           # previsión > 100%: base demasiado baja, no se usa
    "min_analysts": 3,
    # WACC (coste medio ponderado del capital) para comparar con el ROIC
    "wacc": {
        "risk_free_default": 0.043,
        "equity_risk_premium": 0.05,
        "default_beta": 1.0,
        "beta_min": 0.3, "beta_max": 3.0,
        "debt_spread_default": 0.015,
    },
    "min_score_to_display": 60.0,
    "sec_url": "https://www.sec.gov/files/company_tickers_exchange.json",
    "sec_exchanges": {"NYSE", "Nasdaq", "CBOE", "TXSE"},
    "min_market_cap": float(os.getenv("MIN_MARKET_CAP", "1000000000")),
    "workers_per_shard": int(os.getenv("WORKERS", "3")),
}

# Universo base global (puedes ampliarlo: cualquier ticker de Yahoo Finance)
DEFAULT_TICKERS = [
    # US Tech & Quality
    "ADBE", "BKNG", "MSFT", "GOOGL", "AAPL", "META", "NVDA", "V", "MA",
    "CRM", "INTU", "SNPS", "CDNS", "NOW", "ORCL", "TXN", "QCOM", "AMAT",
    # US Consumer, Healthcare & Industrials
    "COST", "UNH", "ISRG", "SYK", "TMO", "DHR", "SPGI", "MCO", "UNP", "CPRT",
    # Europa & Internacional
    "ASML", "NVO", "MC.PA", "RMS.PA", "OR.PA", "ITX.MC", "AMS.MC",
    "TSM", "MELI", "CSU.TO",
]

FISHER_LABELS = [
    "Crecimiento de ventas > 8%",
    "Margen bruto > 45% (pricing power)",
    "Margen operativo > 18%",
    "Margen neto > 12%",
    "ROE > 18%",
    "ROA > 8%",
    "Crecimiento EPS (CAGR 3 años) > 10%",
    "Free cash flow positivo",
    "Caja operativa ≥ 90% del beneficio",
    "Deuda/Patrimonio < 100%",
    "Liquidez corriente > 1,2",
    "Insiders > 1% del capital",
    "Institucionales > 40%",
    "Margen EBITDA > 22%",
    "Cotización 52 semanas > -15%",
]


def get_sp500_tickers() -> List[str]:
    """Obtiene tickers del S&P 500 desde Wikipedia y los combina con globales."""
    try:
        url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
        headers = {"User-Agent": "Mozilla/5.0"}
        html = requests.get(url, headers=headers, timeout=15).text
        tables = pd.read_html(StringIO(html))
        sp500 = tables[0]["Symbol"].str.replace(".", "-", regex=False).tolist()
        return list(dict.fromkeys(DEFAULT_TICKERS + sp500))
    except Exception:
        return DEFAULT_TICKERS


# Sufijos de warrants, units, rights y preferentes en el formato de la SEC
_SEC_JUNK = re.compile(r"-(WT|WS|W|UN|U|RT|R|P.*)$")


def get_sec_tickers() -> List[str]:
    """
    Todas las cotizadas en EE. UU. según la SEC (company_tickers_exchange.json),
    filtrando OTC, warrants/units/rights/preferentes y clases duplicadas (mismo CIK).
    La SEC exige un User-Agent con nombre y email de contacto.
    """
    ua = os.getenv("SEC_USER_AGENT") or "stock-screener contact@example.com"
    resp = requests.get(CONFIG["sec_url"], headers={"User-Agent": ua}, timeout=30)
    resp.raise_for_status()
    payload = resp.json()
    fields = payload.get("fields") or ["cik", "name", "ticker", "exchange"]
    i_cik, i_tk, i_ex = fields.index("cik"), fields.index("ticker"), fields.index("exchange")

    seen_cik, tickers = set(), []
    for row in payload["data"]:
        cik, tk, ex = row[i_cik], row[i_tk], row[i_ex]
        if not tk or ex not in CONFIG["sec_exchanges"]:
            continue
        tk = tk.upper().replace(".", "-")
        if _SEC_JUNK.search(tk):
            continue
        # Nasdaq: 5 letras acabadas en W/U/R suelen ser warrants/units/rights
        if ex == "Nasdaq" and len(tk) == 5 and tk[-1] in "WUR":
            continue
        if cik in seen_cik:
            continue
        seen_cik.add(cik)
        tickers.append(tk)
    return tickers


def build_universe() -> List[str]:
    mode = os.getenv("UNIVERSE", "sec").lower()
    if mode == "curated":
        return list(DEFAULT_TICKERS)
    if mode == "sp500":
        return get_sp500_tickers()
    try:
        sec = get_sec_tickers()
        print(f"SEC: {len(sec)} tickers tras filtrar")
        return list(dict.fromkeys(DEFAULT_TICKERS + sec))
    except Exception as e:
        print(f"No se pudo leer la lista de la SEC ({e}); uso S&P 500.")
        return get_sp500_tickers()


# ------------------------------------------------------------------------------
# Divisas: en ADRs y valores extranjeros Yahoo da la capitalización en la divisa
# de cotización y el free cash flow en la divisa contable. Hay que convertir.
# ------------------------------------------------------------------------------
_FX_CACHE: Dict[Tuple[str, str], Optional[float]] = {}


def fx_rate(from_ccy: str, to_ccy: str) -> Optional[float]:
    if not from_ccy or not to_ccy or from_ccy == to_ccy:
        return 1.0
    key = (from_ccy, to_ccy)
    if key not in _FX_CACHE:
        rate = None
        try:
            hist = yf.Ticker(f"{from_ccy}{to_ccy}=X").history(period="5d")
            if not hist.empty:
                rate = float(hist["Close"].dropna().iloc[-1])
        except Exception:
            rate = None
        _FX_CACHE[key] = rate
    return _FX_CACHE[key]


def financials_to_price_ccy(info: Dict[str, Any]) -> Optional[float]:
    """Factor para pasar cifras contables a la divisa de cotización."""
    price_ccy = info.get("currency") or ""
    fin_ccy = info.get("financialCurrency") or price_ccy
    factor = 1.0
    # Bolsa de Londres cotiza en peniques (GBp)
    if price_ccy == "GBp":
        price_ccy, factor = "GBP", 100.0
    rate = fx_rate(fin_ccy.upper(), price_ccy.upper())
    return None if rate is None else rate * factor


def evaluate_fisher_15_points(info: Dict[str, Any], ticker: str) -> Tuple[float, Optional[List[bool]], str]:
    """
    Evalúa los 15 puntos de Phil Fisher. Devuelve (ratio 0-1, checks, método).
    Si existe ANTHROPIC_API_KEY usa Claude; si no, proxies cuantitativos.
    """
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if api_key:
        try:
            prompt = (
                f"Evalúa la empresa {ticker} ({info.get('longName', ticker)}) según los "
                "15 puntos de calidad de Phil Fisher (ventaja competitiva, I+D, márgenes, "
                "equipo directivo, crecimiento secular, control de costes). "
                "Responde ÚNICAMENTE con un JSON válido: {\"puntos_cumplidos\": <numero 0 a 15>}"
            )
            resp = requests.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json={
                    "model": os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5"),
                    "max_tokens": 100,
                    "temperature": 0,
                    "messages": [{"role": "user", "content": prompt}],
                },
                timeout=20,
            )
            if resp.status_code == 200:
                text = resp.json()["content"][0]["text"]
                data = json.loads(text[text.find("{"):text.rfind("}") + 1])
                pts = max(0.0, min(15.0, float(data["puntos_cumplidos"])))
                return pts / 15.0, None, "claude"
        except Exception:
            pass  # Fallback automático a proxies cuantitativos

    g = lambda k, d=0: (info.get(k) if info.get(k) is not None else d)  # noqa: E731
    checks = [
        g("revenueGrowth") > 0.08,
        g("grossMargins") > 0.45,
        g("operatingMargins") > 0.18,
        g("profitMargins") > 0.12,
        g("returnOnEquity") > 0.18,
        g("returnOnAssets") > 0.08,
        g("epsGrowthAvg3") > 0.10,
        g("freeCashflow") > 0,
        g("operatingCashflow") > g("netIncomeToCommon") * 0.9,
        g("debtToEquity", 999) < 100,
        g("currentRatio") > 1.2,
        g("heldPercentInsiders") > 0.01,
        g("heldPercentInstitutions") > 0.40,
        g("ebitdaMargins") > 0.22,
        g("52WeekChange") > -0.15,
    ]
    checks = [bool(c) for c in checks]
    return sum(checks) / 15.0, checks, "proxies"


def tier_points(key: str, value: Optional[float]) -> Optional[int]:
    """Puntos 6/4/2/0 del tramo. None si no hay dato."""
    if value is None or (isinstance(value, float) and value != value):
        return None
    direction, steps = CONFIG["tiers"][key]
    for limit, pts in steps:
        if (direction == "lower" and value < limit) or (direction == "higher" and value >= limit):
            return pts
    return 0


def tier_rule(key: str, unit: str = "") -> str:
    """Texto de los tramos para la web, p. ej. '<15 = 6 · 15–20 = 4 · 20–30 = 2 · resto 0'."""
    direction, steps = CONFIG["tiers"][key]
    k = 100.0 if unit == "%" else 1.0
    f = lambda v: f"{v * k:g}{unit}".replace(".", ",")  # noqa: E731
    parts = []
    if direction == "lower":
        prev = None
        for limit, pts in steps:
            parts.append((f"< {f(limit)}" if prev is None else f"{f(prev)}–{f(limit)}") + f" = {pts}")
            prev = limit
    else:
        prev = None
        for limit, pts in steps:
            parts.append((f"≥ {f(limit)}" if prev is None else f"{f(limit)}–{f(prev)}") + f" = {pts}")
            prev = limit
    return " · ".join(parts) + " · resto 0"


# ------------------------------------------------------------------------------
# Lectura de estados financieros anuales de Yahoo (columnas = ejercicios,
# la más reciente primero)
# ------------------------------------------------------------------------------
def _row(df, names, i: int = 0) -> Optional[float]:
    if df is None or getattr(df, "empty", True):
        return None
    for n in names:
        if n in df.index:
            try:
                v = float(df.loc[n].iloc[i])
                return None if pd.isna(v) else v
            except (IndexError, TypeError, ValueError):
                return None
    return None


def _ncols(df) -> int:
    return 0 if df is None or getattr(df, "empty", True) else df.shape[1]


def _avg(xs: List[Optional[float]]) -> Tuple[Optional[float], int]:
    xs = [x for x in xs if x is not None]
    return (sum(xs) / len(xs), len(xs)) if xs else (None, 0)


def cagr(series_new_first: List[Optional[float]], max_years: int = 3) -> Tuple[Optional[float], int]:
    """
    Crecimiento compuesto entre el ejercicio más reciente y el primero con valor
    positivo dentro de los últimos max_years años. De positivo a negativo = -100%.
    No es una media aritmética de crecimientos (explota con bases pequeñas).
    """
    s = series_new_first[: max_years + 1]
    if not s or s[0] is None:
        return None, 0
    last = s[0]
    for n in range(len(s) - 1, 0, -1):
        base = s[n]
        if base is not None and base > 0:
            if last <= 0:
                return -1.0, n
            return (last / base) ** (1.0 / n) - 1.0, n
    return None, 0


def eps_series(stock) -> List[Optional[float]]:
    fin = stock.financials
    return [_row(fin, ("Diluted EPS", "Basic EPS"), i) for i in range(min(4, _ncols(fin)))]


def roic_series(stock) -> List[Optional[float]]:
    """ROIC = NOPAT / (deuda + patrimonio − caja), por ejercicio (hasta 3)."""
    fin, bs = stock.financials, stock.balance_sheet
    out = []
    for i in range(min(3, _ncols(fin), _ncols(bs))):
        ebit = _row(fin, ("EBIT", "Operating Income"), i)
        if ebit is None:
            out.append(None)
            continue
        tax, pretax = _row(fin, ("Tax Provision",), i), _row(fin, ("Pretax Income",), i)
        rate = 0.21 if not pretax or tax is None else max(0.0, min(0.40, tax / pretax))
        debt = _row(bs, ("Total Debt",), i) or 0.0
        eq = _row(bs, ("Stockholders Equity", "Common Stock Equity"), i) or 0.0
        cash = _row(bs, ("Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments"), i) or 0.0
        ic = debt + eq - cash
        out.append(ebit * (1 - rate) / ic if ic > 0 else None)
    return out


def _net_income(fin, i):
    return _row(fin, ("Net Income Common Stockholders", "Net Income"), i)


def roe_series(stock) -> List[Optional[float]]:
    fin, bs = stock.financials, stock.balance_sheet
    out = []
    for i in range(min(3, _ncols(fin), _ncols(bs))):
        ni, eq = _net_income(fin, i), _row(bs, ("Stockholders Equity", "Common Stock Equity"), i)
        out.append(ni / eq if ni is not None and eq and eq > 0 else None)
    return out


def rotce_series(stock) -> List[Optional[float]]:
    """ROTCE = beneficio / (patrimonio − fondo de comercio − intangibles)."""
    fin, bs = stock.financials, stock.balance_sheet
    out = []
    for i in range(min(3, _ncols(fin), _ncols(bs))):
        ni = _net_income(fin, i)
        eq = _row(bs, ("Common Stock Equity", "Stockholders Equity"), i)
        gw = _row(bs, ("Goodwill And Other Intangible Assets",), i)
        if gw is None:
            gw = (_row(bs, ("Goodwill",), i) or 0.0) + (_row(bs, ("Other Intangible Assets",), i) or 0.0)
        tce = (eq or 0.0) - gw
        out.append(ni / tce if ni is not None and tce > 0 else None)
    return out


def bvps_series(stock) -> List[Optional[float]]:
    bs = stock.balance_sheet
    out = []
    for i in range(min(4, _ncols(bs))):
        eq = _row(bs, ("Common Stock Equity", "Stockholders Equity"), i)
        sh = _row(bs, ("Ordinary Shares Number", "Share Issued"), i)
        out.append(eq / sh if eq is not None and sh else None)
    return out


def ffo_series(stock) -> List[Optional[float]]:
    """FFO ≈ beneficio + amortizaciones (aproximación al AFFO: Yahoo no da capex de mantenimiento)."""
    fin, cf = stock.financials, stock.cashflow
    out = []
    for i in range(min(4, _ncols(fin), _ncols(cf))):
        ni = _net_income(fin, i)
        da = _row(cf, ("Depreciation And Amortization", "Depreciation Amortization Depletion"), i)
        out.append(ni + da if ni is not None and da is not None else None)
    return out


def ffo_per_share_series(stock) -> List[Optional[float]]:
    ffo, bs = ffo_series(stock), stock.balance_sheet
    out = []
    for i, f in enumerate(ffo):
        sh = _row(bs, ("Ordinary Shares Number", "Share Issued"), i) if i < _ncols(bs) else None
        out.append(f / sh if f is not None and sh else None)
    return out


def classify(info: Dict[str, Any]) -> str:
    """Enrutado por modelo de negocio (sector/industria de Yahoo)."""
    ind = (info.get("industry") or "").lower()
    sec = (info.get("sector") or "").lower()
    if ind.startswith("reit"):
        return "reit"
    if ind.startswith("banks") or "bank" in ind:
        return "bank"
    if "insurance" in ind and "broker" not in ind:
        return "insurer"
    if ind.startswith("telecom") or sec == "utilities":
        return "infra"
    return "standard"


VARIANT_LABELS = {
    "standard": "Estándar",
    "bank": "Banco",
    "insurer": "Aseguradora",
    "reit": "REIT",
    "infra": "Telecos / utilities",
}


def forecast_data(stock) -> Dict[str, Any]:
    """
    Consenso de analistas: crecimiento del EPS previsto (media ejercicio actual
    y siguiente) y revisión a 90 días del EPS del próximo ejercicio.
    """
    out = {"growth": None, "revision": None, "analysts": 0, "note": ""}
    try:
        est, trend = stock.earnings_estimate, stock.eps_trend
    except Exception:
        out["note"] = "sin previsiones"
        return out
    if est is None or getattr(est, "empty", True):
        out["note"] = "sin previsiones"
        return out

    def val(df, period, col):
        try:
            v = df.loc[period, col]
            return None if v is None or pd.isna(v) else float(v)
        except Exception:
            return None

    analysts = val(est, "+1y", "numberOfAnalysts") or val(est, "0y", "numberOfAnalysts")
    out["analysts"] = int(analysts) if analysts else 0
    if out["analysts"] < CONFIG["min_analysts"]:
        out["note"] = f"solo {out['analysts']} analista(s)"
        return out
    gs = [g for g in (val(est, "0y", "growth"), val(est, "+1y", "growth")) if g is not None]
    if gs:
        g = sum(gs) / len(gs)
        if g <= CONFIG["max_fwd_growth"]:
            out["growth"] = g
        else:
            out["note"] = "previsión > 100%: base demasiado baja, no se usa"
    if trend is not None and not getattr(trend, "empty", True):
        for period in ("+1y", "0y"):
            cur, old = val(trend, period, "current"), val(trend, period, "90daysAgo")
            if cur is not None and old is not None and old > 0:
                out["revision"] = cur / old - 1.0
                break
    out["note"] = out["note"] or f"{out['analysts']} analistas"
    return out


_RF_CACHE: Dict[str, float] = {}


def risk_free_rate() -> float:
    """Rentabilidad del bono de EE. UU. a 10 años (^TNX en Yahoo, en %)."""
    if "rf" not in _RF_CACHE:
        rf = CONFIG["wacc"]["risk_free_default"]
        try:
            hist = yf.Ticker("^TNX").history(period="5d")
            if not hist.empty:
                v = float(hist["Close"].dropna().iloc[-1]) / 100.0
                if 0.0 < v < 0.20:
                    rf = v
        except Exception:
            pass
        _RF_CACHE["rf"] = rf
    return _RF_CACHE["rf"]


def calculate_wacc(stock: yf.Ticker, info: Dict[str, Any], market_cap: float, conv: Optional[float]) -> Optional[float]:
    """
    WACC = E/(E+D)·Ke + D/(E+D)·Kd·(1 − t)
      Ke = libre de riesgo + beta × prima de riesgo  (CAPM)
      Kd = gastos financieros / deuda total del último ejercicio
    """
    w = CONFIG["wacc"]
    try:
        rf = risk_free_rate()
        beta = info.get("beta")
        if beta is None or beta <= 0:
            beta = w["default_beta"]
        beta = max(w["beta_min"], min(w["beta_max"], float(beta)))
        ke = rf + beta * w["equity_risk_premium"]

        fin, bs = stock.financials, stock.balance_sheet
        debt = None
        if bs is not None and not bs.empty and "Total Debt" in bs.index:
            debt = float(bs.loc["Total Debt"].iloc[0])
        if debt is None or pd.isna(debt):
            debt = float(info.get("totalDebt") or 0.0)
        debt = debt * (conv or 1.0)

        interest, tax_rate = None, 0.21
        if fin is not None and not fin.empty:
            if "Interest Expense" in fin.index:
                interest = abs(float(fin.loc["Interest Expense"].iloc[0])) * (conv or 1.0)
            if "Tax Provision" in fin.index and "Pretax Income" in fin.index:
                pt = float(fin.loc["Pretax Income"].iloc[0])
                if pt > 0:
                    tax_rate = max(0.0, min(0.40, float(fin.loc["Tax Provision"].iloc[0]) / pt))
        if interest and debt > 0 and not pd.isna(interest):
            kd = max(0.01, min(0.15, interest / debt))
        else:
            kd = rf + w["debt_spread_default"]

        e, d = market_cap, max(debt, 0.0)
        if e <= 0:
            return None
        return e / (e + d) * ke + d / (e + d) * kd * (1 - tax_rate)
    except Exception:
        return None


def _r(x, n=2):
    return None if x is None else round(float(x), n)


def _ratio(a: Optional[float], b: Optional[float]) -> Optional[float]:
    return a / b if a is not None and b not in (None, 0) else None


def _earnings_days(info: Dict[str, Any]) -> Optional[int]:
    """Días hasta los próximos resultados (None si no hay fecha futura)."""
    now = time.time()
    for k in ("earningsTimestampStart", "earningsTimestamp"):
        ts = info.get(k)
        if ts and ts > now:
            return int((ts - now) // 86400)
    return None


def _gate(key, label, value, unit, points, note="", rule=None, manual=False):
    return {"key": key, "label": label, "value": value, "unit": unit,
            "points": points, "max": 6, "rule": rule or (tier_rule(key, unit) if key in CONFIG["tiers"] else ""),
            "note": note, "manual": manual}


def score_card(variant: str, d: Dict[str, Any], fwd_pe: Optional[float], fwd_g: Optional[float]) -> Dict[str, Any]:
    """
    Puntúa los parámetros financieros (5 gates de 0-6 = 30) y la valuación (30)
    con un P/E forward y un crecimiento previsto dados (para poder repetir el
    cálculo en el caso bajista).
    """
    pct = lambda x: None if x is None else round(x * 100, 1)  # noqa: E731
    flags = []
    value_trap = fwd_pe is not None and 0 < fwd_pe < CONFIG["value_trap_pe"] and fwd_g is not None and fwd_g < 0
    if value_trap:
        flags.append("Trampa de valor: P/E forward < 10 con EPS guiado negativo; el P/E no puntúa")
    pe_pts = 0 if value_trap else (tier_points("fwd_pe", fwd_pe) if fwd_pe and fwd_pe > 0 else 0)
    peg = fwd_pe / (fwd_g * 100.0) if fwd_pe and fwd_pe > 0 and fwd_g and fwd_g > 0 else None
    peg_pts = tier_points("peg", peg) or 0
    peg_note = "P/E forward ÷ crecimiento EPS previsto (consenso)" + ("" if peg is not None else " · sin consenso o crecimiento ≤ 0: 0 puntos")

    gates: List[Dict[str, Any]] = []
    if variant != "reit":
        gates.append(_gate("fwd_pe", "P/E forward", _r(fwd_pe, 1), "", pe_pts,
                           "lectura más alta si las fuentes discrepan" if not value_trap else "trampa de valor"))
        gates.append(_gate("peg", "PEG forward", _r(peg), "", peg_pts, peg_note))

    if variant in ("standard", "infra", "bank"):
        gates.append(_gate("eps_cagr", "Crecimiento EPS (CAGR 3 años)", pct(d["eps_cagr"]), "%",
                           tier_points("eps_cagr", d["eps_cagr"]) or 0, d["eps_note"]))
    if variant in ("standard", "infra"):
        gates.append(_gate("fcf_yield", "FCF yield", pct(d["fcf_yield"]), "%",
                           tier_points("fcf_yield", d["fcf_yield"]) or 0, "free cash flow / capitalización"))
    if variant == "standard":
        pts = tier_points("roic", d["roic_avg"]) or 0
        note = f"media de {d['roic_n']} ejercicio(s)"
        if d["roic_avg"] is not None and d["wacc"] is not None and d["roic_avg"] < d["wacc"]:
            pts = min(pts, CONFIG["roic_below_wacc_cap"])
            note += f" · por debajo del WACC ({pct(d['wacc'])}%): máx. 2"
        gates.append(_gate("roic", "ROIC (media 3 años)", pct(d["roic_avg"]), "%", pts, note))
    if variant == "infra":
        gates.append(_gate("fcf_ev", "FCF yield sobre EV", pct(d["fcf_ev"]), "%",
                           tier_points("fcf_ev", d["fcf_ev"]) or 0, "sustituye al ROIC en negocios intensivos en capital"))
    if variant == "bank":
        gates.append(_gate("nim", "Margen de intereses estable y crecimiento financiado con depósitos", None, "", None,
                           "Yahoo no da el margen de intereses: revisar a mano", rule="sustituye al FCF", manual=True))
        gates.append(_gate("rotce", "ROTCE (media 3 años)", pct(d["rotce_avg"]), "%",
                           tier_points("rotce", d["rotce_avg"]) or 0, f"media de {d['rotce_n']} ejercicio(s) · sustituye al ROIC"))
    if variant == "insurer":
        gates.append(_gate("bvps_cagr", "Valor contable por acción (CAGR 3 años)", pct(d["bvps_cagr"]), "%",
                           tier_points("bvps_cagr", d["bvps_cagr"]) or 0, "sustituye al crecimiento del EPS"))
        gates.append(_gate("combined", "Ratio combinado < 100%", None, "", None,
                           "Yahoo no da el ratio combinado: revisar a mano", rule="sustituye al FCF", manual=True))
        gates.append(_gate("roe_ins", "ROE (media 3 años)", pct(d["roe_avg"]), "%",
                           tier_points("roe_ins", d["roe_avg"]) or 0, f"media de {d['roe_n']} ejercicio(s) · sustituye al ROIC"))
    if variant == "reit":
        p_ffo_g = _ratio(d["p_ffo"], d["ffo_cagr"] * 100) if d["p_ffo"] and d["ffo_cagr"] and d["ffo_cagr"] > 0 else None
        gates.append(_gate("p_ffo", "P/FFO", _r(d["p_ffo"], 1), "", tier_points("p_ffo", d["p_ffo"]) if d["p_ffo"] and d["p_ffo"] > 0 else 0,
                           "sustituye al P/E · FFO = beneficio + amortizaciones (aprox. al AFFO)"))
        gates.append(_gate("p_ffo_g", "P/FFO ÷ crecimiento FFO/acción", _r(p_ffo_g), "", tier_points("p_ffo_g", p_ffo_g) or 0, "sustituye al PEG"))
        gates.append(_gate("ffo_cagr", "FFO por acción (CAGR 3 años)", pct(d["ffo_cagr"]), "%", tier_points("ffo_cagr", d["ffo_cagr"]) or 0, "sustituye al crecimiento del EPS"))
        gates.append(_gate("ffo_payout", "Payout sobre FFO", pct(d["ffo_payout"]), "%", tier_points("ffo_payout", d["ffo_payout"]) if d["ffo_payout"] is not None else 0, "dividendos pagados / FFO · sustituye al FCF"))
        gates.append(_gate("nd_ebitda", "Deuda neta / EBITDA", _r(d["nd_ebitda"], 1), "x", tier_points("nd_ebitda", d["nd_ebitda"]) if d["nd_ebitda"] is not None else 0, "sustituye al ROIC"))

    scored = [g for g in gates if not g["manual"]]
    manual = [g for g in gates if g["manual"]]
    raw = sum(g["points"] for g in scored)
    fin_score = raw / (6.0 * len(scored)) * CONFIG["weights"]["financial_gates"] if scored else 0.0
    if manual:
        flags.append("Gate no calculable con Yahoo (" + ", ".join(g["label"] for g in manual) +
                     "): finanzas reescaladas sobre " + str(len(scored)) + " gates; revisar a mano")

    # Valuación (30): sub-puntuaciones 0-6 ponderadas
    def sub(key, label, value, unit, pts, weight, note=""):
        return {"key": key, "label": label, "value": value, "unit": unit, "points": pts or 0, "max": 6,
                "weight": weight, "score": round((pts or 0) / 6.0 * weight, 1), "rule": tier_rule(key, unit), "note": note}
    if variant in ("standard", "infra"):
        vals = [sub("fwd_pe", "P/E forward", _r(fwd_pe, 1), "", pe_pts, 10),
                sub("fcf_yield", "FCF yield", pct(d["fcf_yield"]), "%", tier_points("fcf_yield", d["fcf_yield"]), 10),
                sub("ev_ebit", "EV / EBIT", _r(d["ev_ebit"], 1), "x", tier_points("ev_ebit", d["ev_ebit"]) if d["ev_ebit"] and d["ev_ebit"] > 0 else 0, 10)]
    elif variant == "bank":
        vals = [sub("fwd_pe", "P/E forward", _r(fwd_pe, 1), "", pe_pts, 15),
                sub("p_tbv", "Precio / valor contable tangible", _r(d["p_tbv"], 2), "x", tier_points("p_tbv", d["p_tbv"]) if d["p_tbv"] and d["p_tbv"] > 0 else 0, 15)]
    elif variant == "insurer":
        vals = [sub("fwd_pe", "P/E forward", _r(fwd_pe, 1), "", pe_pts, 15),
                sub("p_b_ins", "Precio / valor contable", _r(d["p_b"], 2), "x", tier_points("p_b_ins", d["p_b"]) if d["p_b"] and d["p_b"] > 0 else 0, 15)]
    else:
        vals = [sub("p_ffo", "P/FFO", _r(d["p_ffo"], 1), "", tier_points("p_ffo", d["p_ffo"]) if d["p_ffo"] and d["p_ffo"] > 0 else 0, 15),
                sub("ev_ebitda", "EV / EBITDA", _r(d["ev_ebitda"], 1), "x", tier_points("ev_ebitda", d["ev_ebitda"]) if d["ev_ebitda"] and d["ev_ebitda"] > 0 else 0, 15)]
    val_score = sum(v["score"] for v in vals)
    return {"gates": gates, "valuation": vals, "financial_score": fin_score,
            "valuation_score": val_score, "flags": flags, "manual": bool(manual), "peg": peg}


def analyze_ticker(ticker: str) -> Optional[Dict[str, Any]]:
    try:
        stock = yf.Ticker(ticker)
        info = None
        for attempt in range(3):  # reintentos si Yahoo limita
            try:
                info = stock.info
                break
            except Exception:
                time.sleep(5 * (attempt + 1))
        if not info or not info.get("marketCap"):
            return None
        if info.get("quoteType") not in (None, "EQUITY"):
            return None  # fuera ETFs, fondos, etc.

        market_cap = float(info["marketCap"])
        ccy = info.get("currency") or "USD"
        conv_usd = ((fx_rate("GBP", "USD") or 1.0) / 100.0) if ccy == "GBp" else (fx_rate(ccy.upper(), "USD") or 1.0)
        if market_cap * conv_usd < CONFIG["min_market_cap"]:
            return None

        conv = financials_to_price_ccy(info)   # contable -> divisa de cotización
        k = conv or 1.0
        variant = classify(info)
        fin, bs = stock.financials, stock.balance_sheet

        # --- Datos comunes ---
        eps_cagr, eps_n = cagr(eps_series(stock))
        eps_note = f"CAGR {eps_n} año" + ("s" if eps_n != 1 else "") if eps_cagr is not None else "sin histórico anual suficiente: 0 puntos"
        fcf = info.get("freeCashflow")
        fcf = fcf * conv if fcf is not None and conv is not None else None
        ev = info.get("enterpriseValue")
        ebit = _row(fin, ("EBIT", "Operating Income"))
        ebitda = _row(fin, ("EBITDA", "Normalized EBITDA"))
        roic_avg, roic_n = _avg(roic_series(stock))
        rotce_avg, rotce_n = _avg(rotce_series(stock))
        roe_avg, roe_n = _avg(roe_series(stock))
        bvps_cagr, _ = cagr(bvps_series(stock))
        eq = _row(bs, ("Common Stock Equity", "Stockholders Equity"))
        gw = _row(bs, ("Goodwill And Other Intangible Assets",))
        if gw is None:
            gw = (_row(bs, ("Goodwill",)) or 0.0) + (_row(bs, ("Other Intangible Assets",)) or 0.0)
        debt = _row(bs, ("Total Debt",)) or (info.get("totalDebt") or 0.0) / k
        cash = _row(bs, ("Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments")) or 0.0
        ffo = ffo_series(stock)
        ffo_cagr, _ = cagr(ffo_per_share_series(stock))
        divs = _row(stock.cashflow, ("Cash Dividends Paid", "Common Stock Dividend Paid"))

        d = {
            "eps_cagr": eps_cagr, "eps_note": eps_note,
            "fcf_yield": _ratio(fcf, market_cap) if fcf is not None else None,
            "fcf_ev": _ratio(fcf, ev) if fcf is not None and ev and ev > 0 else None,
            "ev_ebit": _ratio(ev, ebit * k) if ev and ebit and ebit > 0 else None,
            "ev_ebitda": _ratio(ev, ebitda * k) if ev and ebitda and ebitda > 0 else None,
            "roic_avg": roic_avg, "roic_n": roic_n,
            "rotce_avg": rotce_avg, "rotce_n": rotce_n,
            "roe_avg": roe_avg, "roe_n": roe_n,
            "bvps_cagr": bvps_cagr,
            "p_tbv": _ratio(market_cap, (eq - gw) * k) if eq and eq - gw > 0 else None,
            "p_b": _ratio(market_cap, eq * k) if eq and eq > 0 else None,
            "p_ffo": _ratio(market_cap, ffo[0] * k) if ffo and ffo[0] and ffo[0] > 0 else None,
            "ffo_cagr": ffo_cagr,
            "ffo_payout": _ratio(abs(divs), ffo[0]) if divs is not None and ffo and ffo[0] and ffo[0] > 0 else None,
            "nd_ebitda": _ratio(debt - cash, ebitda) if ebitda and ebitda > 0 else None,
            "wacc": calculate_wacc(stock, info, market_cap, conv),
        }

        fca = forecast_data(stock)
        fwd_pe = info.get("forwardPE")
        fwd_pe = float(fwd_pe) if fwd_pe and fwd_pe > 0 else None

        # 1. CALIDAD (Fisher, 40)
        fisher_ratio, fisher_checks, fisher_method = evaluate_fisher_15_points({**info, "epsGrowthAvg3": eps_cagr or 0.0}, ticker)
        score_quality = fisher_ratio * CONFIG["weights"]["quality_fisher"]

        # 2 y 3. FINANZAS (30) Y VALUACIÓN (30)
        card = score_card(variant, d, fwd_pe, fca["growth"])
        total = round(score_quality + card["financial_score"] + card["valuation_score"], 1)

        # --- Caso bajista: EPS FY+1 -7% sobre el último EPS anual ---
        downside = None
        price = info.get("currentPrice") or info.get("regularMarketPrice")
        trailing_eps = info.get("trailingEps")
        g_down = CONFIG["downside_eps_growth"]
        if variant != "reit" and fca["growth"] is not None and fca["growth"] <= g_down:
            # El consenso ya es peor que el caso bajista: el caso bajista es el base
            downside = {"fwd_pe": _r(fwd_pe, 1), "growth": fca["growth"], "score": total}
        elif variant != "reit" and price and trailing_eps and trailing_eps > 0:
            pe_down = price / (trailing_eps * (1 + g_down))
            card_d = score_card(variant, d, pe_down, g_down)
            s_down = round(score_quality + card_d["financial_score"] + card_d["valuation_score"], 1)
            downside = {"fwd_pe": _r(pe_down, 1), "growth": g_down, "score": min(s_down, total)}

        # --- Veredicto ---
        flags = list(card["flags"])
        lo, hi = CONFIG["tiebreak_band"]
        rev = fca["revision"]
        if total < lo:
            verdict = "fail"
        elif total <= hi and rev is not None and rev < 0:
            verdict = "fail"
            flags.append(f"Desempate {lo:g}–{hi:g}: revisiones de EPS a la baja ({rev * 100:.1f}% en 90 días)")
        elif total < CONFIG["pass_score"]:
            verdict = "borderline"
            if rev is not None and rev > 0:
                flags.append(f"Revisiones al alza ({rev * 100:.1f}%), pero por debajo de 80")
        else:
            verdict = "pass"
            if total <= hi and rev is None:
                flags.append("Zona de desempate sin datos de revisiones")
            if card["manual"]:
                verdict = "conditional"
            if downside is None and variant != "reit":
                verdict = "conditional"
                flags.append("Sin EPS para el caso bajista: no se puede confirmar")
            elif downside and downside["score"] < CONFIG["pass_score"]:
                verdict = "conditional"
                flags.append(f"Caso bajista (EPS {g_down * 100:.0f}%): {downside['score']:g} < 80")
        days = _earnings_days(info)
        if days is not None and days <= CONFIG["earnings_window_days"] and verdict in ("pass", "conditional", "borderline"):
            verdict = "provisional"
            flags.append(f"Resultados en {days} días: puntuar de nuevo tras publicar")

        div_y = info.get("trailingAnnualDividendYield")
        if div_y and div_y > 0:
            flags.append(f"Dividendo {div_y * 100:.2f}%: en Irlanda tributa al tipo marginal, no al 33% de CGT")

        return {
            "ticker": ticker,
            "name": (info.get("shortName") or info.get("longName") or ticker),
            "sector": info.get("sector"),
            "industry": info.get("industry"),
            "country": info.get("country"),
            "currency": info.get("currency"),
            "price": _r(price),
            "market_cap": market_cap,
            "variant": variant,
            "score": total,
            "verdict": verdict,
            "flags": flags,
            "earnings_in_days": days,
            "pillars": {
                "quality": round(score_quality, 1),
                "financial": round(card["financial_score"], 1),
                "valuation": round(card["valuation_score"], 1),
            },
            "gates": card["gates"],
            "valuation": card["valuation"],
            "downside": downside,
            "forecast": {k2: fca[k2] for k2 in ("growth", "revision", "analysts", "note")},
            "wacc": _r(d["wacc"] * 100, 1) if d["wacc"] is not None else None,
            "roic": _r(roic_avg * 100, 1) if roic_avg is not None else None,
            "eps_cagr": _r(eps_cagr * 100, 1) if eps_cagr is not None else None,
            "fwd_pe": _r(fwd_pe, 1),
            "fisher_method": fisher_method,
            "fisher_points": round(fisher_ratio * 15, 1),
            "fisher_checks": fisher_checks,
        }
    except Exception as e:
        if os.getenv("DEBUG"):
            import traceback
            traceback.print_exc()
        return None


# ==============================================================================
# SALIDAS
# ==============================================================================
def _clean(x: Any) -> Any:
    """Sustituye NaN/infinito por None: el navegador no acepta NaN en un JSON."""
    if isinstance(x, float):
        return x if x == x and x not in (float("inf"), float("-inf")) else None
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    return x


def _dump(obj: Any, f) -> None:
    json.dump(_clean(obj), f, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


VERDICT_LABELS = {
    "pass": "Pasa", "conditional": "Pasa condicional", "provisional": "Provisional",
    "borderline": "Al límite", "fail": "No pasa",
}


def write_site(results: List[Dict[str, Any]], out_dir: str = "site") -> None:
    """index.json ligero para el ranking + un JSON por empresa en c/."""
    os.makedirs(os.path.join(out_dir, "c"), exist_ok=True)
    index = {
        "updated": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "weights": CONFIG["weights"],
        "pass_score": CONFIG["pass_score"],
        "fisher_labels": FISHER_LABELS,
        "variants": VARIANT_LABELS,
        "verdicts": VERDICT_LABELS,
        "columns": ["ticker", "name", "score", "quality", "financial", "valuation", "sector",
                    "verdict", "variant", "fwd_pe", "eps_cagr", "roic", "wacc"],
        "companies": [
            [r["ticker"], r["name"], r["score"], r["pillars"]["quality"], r["pillars"]["financial"],
             r["pillars"]["valuation"], r.get("sector"), r["verdict"], r["variant"],
             r.get("fwd_pe"), r.get("eps_cagr"), r.get("roic"), r.get("wacc")]
            for r in results
        ],
    }
    with open(os.path.join(out_dir, "index.json"), "w", encoding="utf-8") as f:
        _dump(index, f)
    for r in results:
        with open(os.path.join(out_dir, "c", f"{r['ticker']}.json"), "w", encoding="utf-8") as f:
            _dump(r, f)


def write_reports(results: List[Dict[str, Any]]) -> None:
    df = pd.DataFrame([{
        "Ticker": r["ticker"],
        "Empresa": r["name"][:28],
        "Sector": r.get("sector"),
        "Variante": VARIANT_LABELS.get(r["variant"], r["variant"]),
        "Score": r["score"],
        "Veredicto": VERDICT_LABELS.get(r["verdict"], r["verdict"]),
        "Calidad (40)": r["pillars"]["quality"],
        "Valuación (30)": r["pillars"]["valuation"],
        "Finanzas (30)": r["pillars"]["financial"],
        "Caso bajista": (r.get("downside") or {}).get("score"),
        **{g["label"]: g["value"] for g in r["gates"] if not g["manual"]},
        "Avisos": " | ".join(r.get("flags") or []),
    } for r in results])
    df.to_csv("screener_results.csv", index=False)

    top_df = df[df["Score"] >= CONFIG["min_score_to_display"]]
    cols = ["Ticker", "Empresa", "Variante", "Score", "Veredicto", "Calidad (40)", "Valuación (30)", "Finanzas (30)", "Caso bajista"]
    print(f"\n=== {len(df)} compañías evaluadas, {len(top_df)} con score >= {CONFIG['min_score_to_display']:.0f} ===")
    print(top_df[cols].head(50).to_markdown(index=False))

    summary_path = os.getenv("GITHUB_STEP_SUMMARY")
    if summary_path:
        passes = df[df["Score"] >= CONFIG["pass_score"]]
        with open(summary_path, "a", encoding="utf-8") as f:
            f.write("## Screener · Calidad Fisher 40 + Valuación 30 + Finanzas 30\n\n")
            f.write(f"Compañías evaluadas: **{len(df)}** | Score ≥ {CONFIG['pass_score']:.0f}: **{len(passes)}**\n\n")
            if not top_df.empty:
                f.write(top_df[cols].head(200).to_markdown(index=False))
            else:
                f.write("Ninguna compañía superó el umbral mínimo en esta ejecución.\n")


# ==============================================================================
# PASOS
# ==============================================================================
def cmd_universe() -> None:
    tickers = build_universe()
    with open("universe.json", "w") as f:
        json.dump(tickers, f)
    print(f"Universo: {len(tickers)} tickers")


def load_universe() -> List[str]:
    if os.path.exists("universe.json"):
        with open("universe.json") as f:
            return json.load(f)
    return build_universe()


def cmd_scan(shard: int, shards: int) -> None:
    tickers = load_universe()[shard::shards]
    print(f"Parte {shard + 1}/{shards}: {len(tickers)} tickers")
    results, done = [], 0
    with ThreadPoolExecutor(max_workers=CONFIG["workers_per_shard"]) as pool:
        for res in pool.map(analyze_ticker, tickers):
            done += 1
            if res:
                results.append(res)
            if done % 100 == 0:
                print(f"  {done}/{len(tickers)} procesados, {len(results)} válidos")
    os.makedirs("shards", exist_ok=True)
    with open(f"shards/shard_{shard}.json", "w", encoding="utf-8") as f:
        _dump(results, f)
    print(f"Parte {shard + 1}: {len(results)} empresas evaluadas")


def cmd_merge() -> None:
    results: Dict[str, Dict[str, Any]] = {}
    for path in glob.glob("shards/**/*.json", recursive=True):
        with open(path, encoding="utf-8") as f:
            for r in json.load(f):
                results[r["ticker"]] = r
    if not results:
        print("No se obtuvieron resultados.")
        sys.exit(1)
    ordered = sorted(results.values(), key=lambda r: r["score"], reverse=True)
    write_site(ordered)
    write_reports(ordered)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", nargs="?", default="all", choices=["all", "universe", "scan", "merge"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    a = ap.parse_args()
    if a.step == "universe":
        cmd_universe()
    elif a.step == "scan":
        cmd_scan(a.shard, a.shards)
    elif a.step == "merge":
        cmd_merge()
    else:
        cmd_universe()
        cmd_scan(0, 1)
        cmd_merge()


if __name__ == "__main__":
    main()
