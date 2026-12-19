"""GICS 11-sector + sub-industry taxonomy, leveraged intraday sleeve & dynamic liquidity universe (v3).

Fixes v2 misclassifications:
  - COST -> XLP (Consumer Staples), not XLY
  - CEG, VST -> XLU (Utilities), not XLE
  - BR -> XLI (Industrials / Professional Services), not XLF
  - Separates GICS 11 sectors from sub-industry ETFs (SMH, IGV, XBI, KRE).
"""

from __future__ import annotations

import math
from typing import Any

from trading_algorithms.models import LiveQuote, MarketContext, OHLCVBar

# Official GICS 11 Sector Select SPDR ETFs
GICS_SECTOR_ETFS: dict[str, str] = {
    "XLK": "Information Technology",
    "XLC": "Communication Services",
    "XLY": "Consumer Discretionary",
    "XLP": "Consumer Staples",
    "XLF": "Financials",
    "XLI": "Industrials",
    "XLE": "Energy",
    "XLV": "Health Care",
    "XLB": "Materials",
    "XLRE": "Real Estate",
    "XLU": "Utilities",
}

# Thematic / Sub-Industry ETFs tracked separately from GICS 11 sectors
SUB_INDUSTRY_ETFS: dict[str, str] = {
    "SMH": "Semiconductors",
    "IGV": "Software",
    "XBI": "Biotechnology",
    "KRE": "Regional Banks",
}

# Leveraged bull intraday-only ETFs (unified 10-15% cap shared with leveraged bear ETFs)
LEVERAGED_INTRADAY_ETFS: dict[str, str] = {
    "SOXL": "SMH",   # 3x Semiconductors -> tracks SMH/XLK
    "TQQQ": "XLK",   # 3x Nasdaq-100 -> tracks QQQ/XLK
    "UPRO": "SPY",   # 3x S&P 500 -> tracks SPY
    "SPXL": "SPY",   # 3x S&P 500 -> tracks SPY
    "TECL": "XLK",   # 3x Technology -> tracks XLK
    "QLD": "XLK",    # 2x Nasdaq-100 -> tracks QQQ/XLK
    "SSO": "SPY",    # 2x S&P 500 -> tracks SPY
    "TNA": "IWM",    # 3x Russell 2000 -> tracks IWM
}

# 1x Inverse ETFs (tactical bear exposure; multi-day permitted with strict squeeze stops)
INVERSE_ETFS: dict[str, dict[str, Any]] = {
    "SH": {"leverage": 1.0, "direction": "bear", "underlying": "SPY", "sector": None, "sub_industry": None},
    "PSQ": {"leverage": 1.0, "direction": "bear", "underlying": "QQQ", "sector": "XLK", "sub_industry": None},
    "RWM": {"leverage": 1.0, "direction": "bear", "underlying": "IWM", "sector": None, "sub_industry": None},
}

# 3x Leveraged Inverse ETFs (intraday-only default; share unified 10-15% leveraged ETF cap)
LEVERAGED_INVERSE_ETFS: dict[str, dict[str, Any]] = {
    "SPXS": {"leverage": 3.0, "direction": "bear", "underlying": "SPY", "sector": None, "sub_industry": None},
    "SQQQ": {"leverage": 3.0, "direction": "bear", "underlying": "QQQ", "sector": "XLK", "sub_industry": None},
    "SOXS": {"leverage": 3.0, "direction": "bear", "underlying": "SMH", "sector": "XLK", "sub_industry": "SMH"},
    "TZA": {"leverage": 3.0, "direction": "bear", "underlying": "IWM", "sector": None, "sub_industry": None},
}

LEVERAGED_ETF_META: dict[str, dict[str, Any]] = {
    "SOXL": {"leverage": 3.0, "direction": "bull", "underlying": "SMH", "sector": "XLK", "sub_industry": "SMH"},
    "TQQQ": {"leverage": 3.0, "direction": "bull", "underlying": "QQQ", "sector": "XLK", "sub_industry": None},
    "UPRO": {"leverage": 3.0, "direction": "bull", "underlying": "SPY", "sector": None, "sub_industry": None},
    "SPXL": {"leverage": 3.0, "direction": "bull", "underlying": "SPY", "sector": None, "sub_industry": None},
    "TECL": {"leverage": 3.0, "direction": "bull", "underlying": "XLK", "sector": "XLK", "sub_industry": None},
    "QLD": {"leverage": 2.0, "direction": "bull", "underlying": "QQQ", "sector": "XLK", "sub_industry": None},
    "SSO": {"leverage": 2.0, "direction": "bull", "underlying": "SPY", "sector": None, "sub_industry": None},
    "TNA": {"leverage": 3.0, "direction": "bull", "underlying": "IWM", "sector": None, "sub_industry": None},
    **LEVERAGED_INVERSE_ETFS,
}

# Backward-compatible union used for quote pre-fetching
SECTOR_ETFS: dict[str, str] = {
    **GICS_SECTOR_ETFS,
    "SMH": "Semiconductors",
}

# Canonical Yahoo Finance / FMP / GICS raw sector names -> SPDR GICS 11 ETF codes
RAW_SECTOR_TO_GICS_ETF: dict[str, str] = {
    "technology": "XLK",
    "information technology": "XLK",
    "info tech": "XLK",
    "it": "XLK",
    "communication services": "XLC",
    "telecommunication services": "XLC",
    "communications": "XLC",
    "telecom": "XLC",
    "consumer cyclical": "XLY",
    "consumer discretionary": "XLY",
    "consumer defensive": "XLP",
    "consumer staples": "XLP",
    "financial services": "XLF",
    "financials": "XLF",
    "financial": "XLF",
    "industrials": "XLI",
    "industrial": "XLI",
    "energy": "XLE",
    "healthcare": "XLV",
    "health care": "XLV",
    "basic materials": "XLB",
    "materials": "XLB",
    "real estate": "XLRE",
    "utilities": "XLU",
    "utility": "XLU",
}

# Runtime dynamic GICS sector map populated from stock-api/data/*.json (curated TICKER_GICS_SECTOR_MAP always wins)
DYNAMIC_TICKER_GICS_SECTOR_MAP: dict[str, str] = {}


def normalize_gics_sector_code(raw_sector: str | None) -> str | None:
    """Normalize a raw GICS/Yahoo/FMP sector name or SPDR ETF symbol to one of the 11 GICS ETFs."""
    if not raw_sector:
        return None
    cleaned = str(raw_sector).strip()
    if not cleaned:
        return None
    upper = cleaned.upper()
    if upper in GICS_SECTOR_ETFS:
        return upper
    return RAW_SECTOR_TO_GICS_ETF.get(cleaned.lower())


def register_dynamic_gics_sectors(
    mapping: dict[str, str] | None,
    *,
    clear_existing: bool = False,
) -> int:
    """Register dynamic ticker -> GICS sector mappings (never overrides curated TICKER_GICS_SECTOR_MAP)."""
    if clear_existing:
        DYNAMIC_TICKER_GICS_SECTOR_MAP.clear()
    if not mapping:
        return 0
    added = 0
    for raw_sym, raw_sec in mapping.items():
        sym = str(raw_sym or "").strip().upper()
        if not sym or sym in TICKER_GICS_SECTOR_MAP:
            continue
        norm = normalize_gics_sector_code(raw_sec)
        if norm:
            DYNAMIC_TICKER_GICS_SECTOR_MAP[sym] = norm
            added += 1
    return added


# Accurate GICS Sector mapping (curated S&P 500 / Nasdaq-100 / Stock on Tap universe + GICS corrections)
TICKER_GICS_SECTOR_MAP: dict[str, str] = {
    # Information Technology (XLK) — includes held/active ANT, WDC, COHR, BB, IONQ, CRDO, APP
    "NVDA": "XLK", "AMD": "XLK", "AVGO": "XLK", "MU": "XLK", "TSM": "XLK",
    "MRVL": "XLK", "KLAC": "XLK", "LRCX": "XLK", "AMAT": "XLK", "QCOM": "XLK", "ARM": "XLK",
    "INTC": "XLK", "TXN": "XLK", "ADI": "XLK", "NXPI": "XLK", "ON": "XLK", "MCHP": "XLK",
    "MPWR": "XLK", "ASML": "XLK", "ENTG": "XLK", "MTSI": "XLK", "SIMO": "XLK", "ALAB": "XLK",
    "CRDO": "XLK", "COHR": "XLK", "AAOI": "XLK", "LITE": "XLK", "CIEN": "XLK", "ANET": "XLK",
    "WDC": "XLK", "STX": "XLK", "SNDK": "XLK", "NTAP": "XLK", "PURE": "XLK", "PSTG": "XLK",
    "DELL": "XLK", "HPE": "XLK", "HPQ": "XLK", "SMCI": "XLK", "IBM": "XLK", "CSCO": "XLK",
    "AAPL": "XLK", "MSFT": "XLK", "ORCL": "XLK", "PLTR": "XLK", "CRWD": "XLK",
    "PANW": "XLK", "CRM": "XLK", "NOW": "XLK", "ADBE": "XLK", "APP": "XLK",
    "ACN": "XLK", "INTU": "XLK", "SNPS": "XLK", "CDNS": "XLK", "ADSK": "XLK", "FTNT": "XLK",
    "WDAY": "XLK", "DDOG": "XLK", "SNOW": "XLK", "NET": "XLK", "ZS": "XLK", "OKTA": "XLK",
    "MDB": "XLK", "TEAM": "XLK", "HUBS": "XLK", "IOT": "XLK", "DOCU": "XLK", "TWLO": "XLK",
    "ANT": "XLK", "BB": "XLK", "IONQ": "XLK", "RGTI": "XLK", "QBTS": "XLK", "QUBT": "XLK",
    "CRWV": "XLK", "NBIS": "XLK", "WULF": "XLK", "IREN": "XLK", "CORZ": "XLK", "VNET": "XLK",
    "OUST": "XLK", "FSLR": "XLK", "ENPH": "XLK", "SEDG": "XLK", "APH": "XLK", "TEL": "XLK",
    "GLW": "XLK", "KEYS": "XLK", "TRMB": "XLK", "ZBRA": "XLK", "GDDY": "XLK", "GEN": "XLK",
    "XLK": "XLK", "VGT": "XLK", "SMH": "XLK", "SOXX": "XLK", "IGV": "XLK", "CIBR": "XLK",
    "SOXL": "XLK", "TQQQ": "XLK", "TECL": "XLK", "QLD": "XLK", "NVDL": "XLK",
    "PSQ": "XLK", "SQQQ": "XLK", "SOXS": "XLK",
    # Communication Services (XLC)
    "META": "XLC", "GOOGL": "XLC", "GOOG": "XLC", "NFLX": "XLC",
    "SPOT": "XLC", "CMCSA": "XLC", "DIS": "XLC", "TMUS": "XLC",
    "T": "XLC", "VZ": "XLC", "CHTR": "XLC", "EA": "XLC", "TTWO": "XLC", "RBLX": "XLC",
    "RDDT": "XLC", "PINS": "XLC", "SNAP": "XLC", "TTD": "XLC", "WBD": "XLC", "LYV": "XLC",
    "TIMB": "XLC", "FDN": "XLC", "XLC": "XLC",
    # Consumer Discretionary (XLY)
    "AMZN": "XLY", "TSLA": "XLY", "HD": "XLY", "BKNG": "XLY",
    "PDD": "XLY", "MELI": "XLY", "MCD": "XLY", "NKE": "XLY",
    "LOW": "XLY", "TJX": "XLY", "SBUX": "XLY", "CMG": "XLY", "ORLY": "XLY", "AZO": "XLY",
    "ROST": "XLY", "MAR": "XLY", "HLT": "XLY", "ABNB": "XLY", "DASH": "XLY", "DKNG": "XLY",
    "LULU": "XLY", "GM": "XLY", "F": "XLY", "STLA": "XLY", "RIVN": "XLY", "LCID": "XLY",
    "LVWR": "XLY", "DHI": "XLY", "LEN": "XLY", "PHM": "XLY", "HAS": "XLY", "BABA": "XLY",
    "JD": "XLY", "CVNA": "XLY", "CAVA": "XLY", "SHAK": "XLY", "RCL": "XLY", "CCL": "XLY",
    "XHB": "XLY", "XRT": "XLY", "TSLL": "XLY", "XLY": "XLY",
    # Consumer Staples (XLP) - COST corrected from XLY -> XLP
    "COST": "XLP", "WMT": "XLP", "PG": "XLP", "KO": "XLP", "PEP": "XLP",
    "PM": "XLP", "MO": "XLP", "MDLZ": "XLP", "CL": "XLP", "KMB": "XLP", "GIS": "XLP",
    "KR": "XLP", "SYY": "XLP", "TGT": "XLP", "MNST": "XLP", "STZ": "XLP", "EL": "XLP",
    "KHC": "XLP", "HSY": "XLP", "ENR": "XLP", "XLP": "XLP",
    # Financials (XLF) — includes held/active APO, ICE, SOFI, FISV, MARA
    "JPM": "XLF", "GS": "XLF", "MS": "XLF", "V": "XLF", "MA": "XLF",
    "ICE": "XLF", "BLK": "XLF", "SCHW": "XLF", "BAC": "XLF",
    "C": "XLF", "WFC": "XLF", "AXP": "XLF", "SPGI": "XLF", "MCO": "XLF", "CME": "XLF",
    "CB": "XLF", "PGR": "XLF", "TRV": "XLF", "ALL": "XLF", "MMC": "XLF", "AON": "XLF",
    "APO": "XLF", "BX": "XLF", "KKR": "XLF", "ARES": "XLF", "CG": "XLF", "OWL": "XLF",
    "BRK-B": "XLF", "BRK.B": "XLF", "USB": "XLF", "PNC": "XLF", "TFC": "XLF", "COF": "XLF",
    "FIS": "XLF", "FISV": "XLF", "FI": "XLF", "PYPL": "XLF", "XYZ": "XLF", "SQ": "XLF",
    "AFRM": "XLF", "UPST": "XLF", "SOFI": "XLF", "HOOD": "XLF", "COIN": "XLF", "MARA": "XLF",
    "RIOT": "XLF", "CLSK": "XLF", "NU": "XLF", "XP": "XLF", "BBD": "XLF", "INTR": "XLF",
    "XLF": "XLF", "KRE": "XLF", "KBE": "XLF", "FINX": "XLF",
    # Industrials (XLI) - BR corrected from XLF -> XLI; includes held/active AXON, CPRT
    "GE": "XLI", "CAT": "XLI", "RTX": "XLI", "UBER": "XLI", "ETN": "XLI",
    "DE": "XLI", "BR": "XLI", "HON": "XLI", "UNP": "XLI",
    "AXON": "XLI", "GEV": "XLI", "VRT": "XLI", "PWR": "XLI", "STRL": "XLI", "EME": "XLI",
    "FIX": "XLI", "URI": "XLI", "CPRT": "XLI", "PH": "XLI", "ITW": "XLI", "EMR": "XLI",
    "CARR": "XLI", "TT": "XLI", "JCI": "XLI", "ROK": "XLI", "AME": "XLI", "SWK": "XLI",
    "LMT": "XLI", "NOC": "XLI", "GD": "XLI", "LHX": "XLI", "BA": "XLI", "HWM": "XLI",
    "TDG": "XLI", "HEI": "XLI", "KTOS": "XLI", "RKLB": "XLI", "ASTS": "XLI", "JOBY": "XLI",
    "ACHR": "XLI", "FDX": "XLI", "UPS": "XLI", "CSX": "XLI", "NSC": "XLI", "DAL": "XLI",
    "UAL": "XLI", "AAL": "XLI", "LUV": "XLI", "JBLU": "XLI", "WM": "XLI", "RSG": "XLI",
    "CTAS": "XLI", "ADP": "XLI", "PAYX": "XLI", "FLNC": "XLI", "MIR": "XLI", "ENVX": "XLI",
    "ENVXW": "XLI", "ITA": "XLI", "JETS": "XLI", "XLI": "XLI",
    # Energy (XLE)
    "XOM": "XLE", "CVX": "XLE", "SLB": "XLE", "COP": "XLE",
    "EOG": "XLE", "MPC": "XLE", "PSX": "XLE", "VLO": "XLE", "OXY": "XLE", "HAL": "XLE",
    "BKR": "XLE", "WMB": "XLE", "KMI": "XLE", "OKE": "XLE", "TRGP": "XLE", "KNTK": "XLE",
    "FANG": "XLE", "DVN": "XLE", "EQT": "XLE", "EXE": "XLE", "RIG": "XLE", "CCJ": "XLE",
    "UEC": "XLE", "UGP": "XLE", "XOP": "XLE", "URA": "XLE", "XLE": "XLE",
    # Health Care (XLV)
    "LLY": "XLV", "UNH": "XLV", "ISRG": "XLV", "ABBV": "XLV", "TMO": "XLV", "JNJ": "XLV",
    "MRK": "XLV", "AMGN": "XLV", "GILD": "XLV", "VRTX": "XLV", "REGN": "XLV", "BMY": "XLV",
    "PFE": "XLV", "AZN": "XLV", "NVO": "XLV", "SNY": "XLV", "DHR": "XLV", "ABT": "XLV",
    "MDT": "XLV", "SYK": "XLV", "BSX": "XLV", "EW": "XLV", "ZTS": "XLV", "IDXX": "XLV",
    "DXCM": "XLV", "GEHC": "XLV", "HCA": "XLV", "CI": "XLV", "ELV": "XLV", "HUM": "XLV",
    "CVS": "XLV", "MCK": "XLV", "COR": "XLV", "CAH": "XLV", "HIMS": "XLV", "KYMR": "XLV",
    "PRAX": "XLV", "VERA": "XLV", "MXCT": "XLV", "IHI": "XLV", "XLV": "XLV", "XBI": "XLV",
    # Materials (XLB)
    "LIN": "XLB", "FCX": "XLB", "NEM": "XLB", "SHW": "XLB",
    "APD": "XLB", "ECL": "XLB", "DD": "XLB", "DOW": "XLB", "LYB": "XLB", "PPG": "XLB",
    "NUE": "XLB", "STLD": "XLB", "CLF": "XLB", "SID": "XLB", "AA": "XLB", "ALB": "XLB",
    "MP": "XLB", "UAMY": "XLB", "CF": "XLB", "MOS": "XLB", "CTVA": "XLB", "VMC": "XLB",
    "MLM": "XLB", "AEM": "XLB", "GOLD": "XLB", "WPM": "XLB", "FNV": "XLB", "PAAS": "XLB",
    "AG": "XLB", "AYA": "XLB", "BTG": "XLB", "EGO": "XLB", "EXK": "XLB", "PPTA": "XLB",
    "SA": "XLB", "SBSW": "XLB", "SKE": "XLB", "GDX": "XLB", "XLB": "XLB",
    # Real Estate (XLRE)
    "PLD": "XLRE", "AMT": "XLRE", "EQIX": "XLRE",
    "WELL": "XLRE", "O": "XLRE", "SPG": "XLRE", "DLR": "XLRE", "PSA": "XLRE", "CCI": "XLRE",
    "VICI": "XLRE", "IRM": "XLRE", "CBRE": "XLRE", "CSGP": "XLRE", "AVB": "XLRE", "EQR": "XLRE",
    "MPT": "XLRE", "MPW": "XLRE", "OPEN": "XLRE", "OPENZ": "XLRE", "XLRE": "XLRE",
    # Utilities (XLU) - CEG, VST corrected from XLE -> XLU; includes held PCG
    "CEG": "XLU", "VST": "XLU", "NEE": "XLU", "SO": "XLU", "DUK": "XLU",
    "PCG": "XLU", "AEP": "XLU", "EXC": "XLU", "SRE": "XLU", "XEL": "XLU", "PEG": "XLU",
    "ED": "XLU", "WEC": "XLU", "EIX": "XLU", "ETR": "XLU", "PPL": "XLU", "FE": "XLU",
    "AEE": "XLU", "CMS": "XLU", "D": "XLU", "NRG": "XLU", "TLN": "XLU", "OKLO": "XLU",
    "SMR": "XLU", "ELPC": "XLU", "SBS": "XLU", "XLU": "XLU",
}

TICKER_SUB_INDUSTRY_MAP: dict[str, str] = {
    "NVDA": "SMH", "AMD": "SMH", "AVGO": "SMH", "MU": "SMH", "TSM": "SMH",
    "MRVL": "SMH", "KLAC": "SMH", "LRCX": "SMH", "AMAT": "SMH", "QCOM": "SMH", "ARM": "SMH",
    "INTC": "SMH", "TXN": "SMH", "ADI": "SMH", "NXPI": "SMH", "ON": "SMH", "MCHP": "SMH",
    "MPWR": "SMH", "ASML": "SMH", "ENTG": "SMH", "MTSI": "SMH", "SIMO": "SMH", "ALAB": "SMH",
    "CRDO": "SMH", "SOXL": "SMH", "SOXX": "SMH", "NVDL": "SMH",
    "MSFT": "IGV", "ORCL": "IGV", "PLTR": "IGV", "CRWD": "IGV", "PANW": "IGV",
    "CRM": "IGV", "NOW": "IGV", "ADBE": "IGV", "APP": "IGV", "INTU": "IGV",
    "SNPS": "IGV", "CDNS": "IGV", "ADSK": "IGV", "FTNT": "IGV", "WDAY": "IGV",
    "DDOG": "IGV", "SNOW": "IGV", "NET": "IGV", "ZS": "IGV", "OKTA": "IGV",
    "MDB": "IGV", "TEAM": "IGV", "HUBS": "IGV", "BB": "IGV", "ANT": "IGV",
}

CROSS_SECTOR_LIQUID_SEED: list[str] = [
    "NVDA", "AMD", "AVGO", "MU", "MSFT", "AAPL", "ORCL", "PLTR", "CRWD",
    "META", "GOOGL", "NFLX",
    "AMZN", "TSLA", "HD",
    "COST", "WMT",
    "JPM", "GS", "V",
    "GE", "CAT", "UBER",
    "LLY", "ISRG",
    "XOM", "CVX",
    "LIN", "PLD", "CEG", "NEE",
]


def get_gics_sector(symbol: str) -> str | None:
    sym = symbol.strip().upper()
    return TICKER_GICS_SECTOR_MAP.get(sym) or DYNAMIC_TICKER_GICS_SECTOR_MAP.get(sym)


get_ticker_gics_sector = get_gics_sector


def get_sub_industry(symbol: str) -> str | None:
    return TICKER_SUB_INDUSTRY_MAP.get(symbol.strip().upper())


def is_leveraged_etf(symbol: str) -> bool:
    """True for BOTH bull and bear 2x/3x leveraged ETFs (unified 10-15% account cap)."""
    return symbol.strip().upper() in LEVERAGED_ETF_META


def is_inverse_etf(symbol: str) -> bool:
    """True for any 1x or leveraged inverse (bear) ETF."""
    sym = symbol.strip().upper()
    return sym in INVERSE_ETFS or sym in LEVERAGED_INVERSE_ETFS


def is_bull_leveraged_etf(symbol: str) -> bool:
    meta = LEVERAGED_ETF_META.get(symbol.strip().upper())
    return bool(meta and meta.get("direction") == "bull")


def is_bear_leveraged_etf(symbol: str) -> bool:
    meta = LEVERAGED_ETF_META.get(symbol.strip().upper())
    return bool(meta and meta.get("direction") == "bear")


def get_etf_direction(symbol: str) -> str:
    """Return 'bear' for inverse/leveraged-inverse ETFs, otherwise 'bull'."""
    return "bear" if is_inverse_etf(symbol) else "bull"


def get_leverage_factor(symbol: str) -> float:
    meta = LEVERAGED_ETF_META.get(symbol.strip().upper())
    return float(meta["leverage"]) if meta else 1.0


# Canonical underlying exposure groups to prevent duplicate ETF allocation (e.g. SPY+VOO or QQQ+QQQM)
ETF_UNDERLYING_GROUP_MAP: dict[str, str] = {
    "SPY": "SP500", "IVV": "SP500", "VOO": "SP500", "SPLG": "SP500", "UPRO": "SP500", "SSO": "SP500", "SH": "SP500", "SPXS": "SP500",
    "QQQ": "NASDAQ100", "QQQM": "NASDAQ100", "TQQQ": "NASDAQ100", "QLD": "NASDAQ100", "PSQ": "NASDAQ100", "SQQQ": "NASDAQ100",
    "SMH": "SEMICONDUCTORS", "SOXX": "SEMICONDUCTORS", "SOXL": "SEMICONDUCTORS", "SOXS": "SEMICONDUCTORS",
    "XLK": "US_TECH", "VGT": "US_TECH", "TECL": "US_TECH",
    "IWM": "RUSSELL2000", "VTWO": "RUSSELL2000", "TNA": "RUSSELL2000", "RWM": "RUSSELL2000", "TZA": "RUSSELL2000",
    "DIA": "DOW30",
    "VTI": "US_TOTAL_MARKET", "ITOT": "US_TOTAL_MARKET", "SCHB": "US_TOTAL_MARKET",
    "SCHD": "US_DIVIDEND", "VYM": "US_DIVIDEND", "DGRO": "US_DIVIDEND", "VIG": "US_DIVIDEND",
    "TLT": "LONG_TREASURY", "VGLT": "LONG_TREASURY", "SPTL": "LONG_TREASURY",
    "IEF": "INTERM_TREASURY", "VGIT": "INTERM_TREASURY",
    "SGOV": "TBILL_CASH", "BIL": "TBILL_CASH", "SHV": "TBILL_CASH", "SHY": "SHORT_TREASURY",
    "GLD": "GOLD", "IAU": "GOLD", "GLDM": "GOLD",
}


def get_underlying_group(symbol: str) -> str:
    """Return canonical underlying asset group for an ETF (or the symbol itself if unique)."""
    sym = symbol.strip().upper()
    return ETF_UNDERLYING_GROUP_MAP.get(sym, sym)


# Short-term Treasury ETFs used for optional idle-cash parking (OFF by default; Meritz RP is broker-domain)
CASH_PARKING_ETFS: frozenset[str] = frozenset({"SGOV", "BIL", "SHV", "USFR", "TFLO"})


def is_cash_parking_etf(symbol: str) -> bool:
    """True for short-term T-bill / cash-equivalent parking ETFs (SGOV, BIL, SHV, etc.)."""
    return symbol.strip().upper() in CASH_PARKING_ETFS


# Effective technology/semiconductor underlying overlap weights (0.0..1.0 before leverage multiplier)
# Used to measure combined look-through exposure between leveraged ETFs (TQQQ/TECL/SOXL/QLD)
# and ordinary tech/mega-cap growth equities (NVDA, AAPL, MSFT, AVGO, META, AMZN, GOOGL, etc.).
UNDERLYING_TECH_OVERLAP_WEIGHTS: dict[str, float] = {
    # Leveraged ETFs (pre-leverage underlying tech share)
    "SOXL": 1.00,
    "TECL": 1.00,
    "TQQQ": 0.65,
    "QLD": 0.65,
    "UPRO": 0.32,
    "SSO": 0.32,
    # Unleveraged broad/tech/semi ETFs
    "SMH": 1.00,
    "SOXX": 1.00,
    "XLK": 1.00,
    "IGV": 1.00,
    "QQQ": 0.65,
    "QQQM": 0.65,
    "SPY": 0.32,
    "VOO": 0.32,
    "IVV": 0.32,
    # Mega-cap tech-adjacent equities outside GICS XLK (XLC / XLY Nasdaq-100 heavyweights)
    "META": 0.80,
    "GOOGL": 0.80,
    "GOOG": 0.80,
    "AMZN": 0.70,
    "TSLA": 0.60,
    "NFLX": 0.50,
}


def get_tech_overlap_weight(symbol: str) -> float:
    """Return look-through tech/Nasdaq-100 underlying overlap weight in [0.0, 1.0]."""
    sym = symbol.strip().upper()
    if is_inverse_etf(sym):
        return 0.0
    if sym in UNDERLYING_TECH_OVERLAP_WEIGHTS:
        return UNDERLYING_TECH_OVERLAP_WEIGHTS[sym]
    if get_gics_sector(sym) == "XLK" or get_sub_industry(sym) in ("SMH", "IGV"):
        return 1.0
    return 0.0


def compute_avg_dollar_volume(bars: list[OHLCVBar] | None, lookback: int = 20) -> float | None:
    """Compute average daily dollar volume (close * volume) over trailing bars."""
    if not bars:
        return None
    window = [b for b in bars[-lookback:] if b.close > 0 and b.volume > 0]
    if not window:
        return None
    return sum(b.close * b.volume for b in window) / float(len(window))


def compute_rvol(
    quote_or_vol: LiveQuote | float | None,
    bars: list[OHLCVBar] | None,
    *,
    avg_daily_volume: float | None = None,
    session_fraction_elapsed: float = 1.0,
    lookback: int = 20,
) -> float | None:
    """Compute Relative Volume (RVOL) adjusted for fraction of regular session elapsed."""
    if isinstance(quote_or_vol, LiveQuote):
        # Never mix partial-exchange volume (e.g. IEX ~2.5% share) with consolidated ADV
        src_l = str(quote_or_vol.source or "").strip().lower()
        scope_l = str(quote_or_vol.volume_scope or "consolidated").strip().lower()
        if (
            scope_l == "partial_exchange"
            or src_l in ("alpaca_iex", "alpaca_iex_mid", "tiingo_iex")
        ) and quote_or_vol.avg_daily_volume is None:
            return None
        cur_vol = quote_or_vol.volume
        avg_vol = avg_daily_volume if avg_daily_volume is not None else quote_or_vol.avg_daily_volume
    else:
        cur_vol = quote_or_vol
        avg_vol = avg_daily_volume

    if cur_vol is None or cur_vol <= 0:
        return None
    if (avg_vol is None or avg_vol <= 0) and bars:
        vols = [b.volume for b in bars[-lookback:] if b.volume > 0]
        if vols:
            avg_vol = sum(vols) / float(len(vols))
    if avg_vol is None or avg_vol <= 0:
        return None
    frac = max(0.10, min(1.0, float(session_fraction_elapsed)))
    expected_vol = avg_vol * frac
    if expected_vol <= 0:
        return None
    val = float(cur_vol) / expected_vol
    return round(val, 3) if math.isfinite(val) else None


def build_dynamic_universe(
    seed_symbols: list[str] | None = None,
    market_data: dict[str, list[OHLCVBar]] | None = None,
    *,
    as_of: str | None = None,
    context: MarketContext | None = None,
    live_quote_details: dict[str, LiveQuote] | None = None,
    min_price_usd: float = 10.0,
    min_avg_dollar_volume_usd: float = 20_000_000.0,
    max_spread_bps: float = 35.0,
    include_top_picks: bool = False,
    top_picks_horizons: list[str] | None = None,
    min_quant_score: float = 82.0,
) -> list[str]:
    """Build a dynamic, liquidity-screened candidate universe from seed + live quotes + top_picks."""
    md = market_data or {}
    quotes_map = (
        live_quote_details
        if live_quote_details is not None
        else (context.live_quote_details if context is not None else {})
    )
    pool: list[str] = []
    seen: set[str] = set()

    def _add(sym: str) -> None:
        s = sym.strip().upper()
        if s and s not in seen:
            seen.add(s)
            pool.append(s)

    for s in (seed_symbols if seed_symbols is not None else CROSS_SECTOR_LIQUID_SEED):
        _add(s)

    if include_top_picks and context and context.top_picks:
        for hz in (top_picks_horizons or ["short_term", "mid_term", "overall"]):
            for item in context.top_picks.get(hz, []) or []:
                if not isinstance(item, dict) or not bool(item.get("passed_gate", False)):
                    continue
                try:
                    sc = float(item.get("score") or 0.0)
                except (TypeError, ValueError):
                    sc = 0.0
                if sc >= min_quant_score:
                    _add(str(item.get("ticker") or item.get("symbol") or ""))

    screened: list[str] = []
    for sym in pool:
        bars = md.get(sym) or []
        if as_of and bars:
            bars = [b for b in bars if b.date[:10] <= as_of[:10]]
        q = quotes_map.get(sym)

        px = q.price if (q is not None and q.price > 0) else (bars[-1].close if bars else None)
        if px is not None and px < min_price_usd:
            continue

        adv = compute_avg_dollar_volume(bars, lookback=20)
        if adv is not None and adv < min_avg_dollar_volume_usd:
            continue

        if q is not None and q.bid is not None and q.ask is not None and q.bid > 0 and q.ask > 0:
            mid = (q.bid + q.ask) / 2.0
            if mid > 0 and ((q.ask - q.bid) / mid) * 10000.0 > max_spread_bps:
                continue

        screened.append(sym)
    return screened
