"""GICS 11-sector + sub-industry taxonomy, leveraged intraday sleeve & dynamic liquidity universe (v3).

Fixes v2 misclassifications:
  - COST -> XLP (Consumer Staples), not XLY
  - CEG, VST -> XLU (Utilities), not XLE
  - BR -> XLI (Industrials / Professional Services), not XLF
  - Separates GICS 11 sectors from sub-industry ETFs (SMH, IGV, XBI, KRE).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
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

# GICS L1 numeric code <-> SPDR Sector ETF bidirectional mapping (SSOT v2.0.0)
GICS_CODE_TO_SPDR_ETF: dict[str, str] = {
    "10": "XLE",
    "15": "XLB",
    "20": "XLI",
    "25": "XLY",
    "30": "XLP",
    "35": "XLV",
    "40": "XLF",
    "45": "XLK",
    "50": "XLC",
    "55": "XLU",
    "60": "XLRE",
}
SPDR_ETF_TO_GICS_CODE: dict[str, str] = {v: k for k, v in GICS_CODE_TO_SPDR_ETF.items()}

# Dual-class issuer normalization (4 US duplicate share-class pairs + dot-notation aliases)
DUAL_CLASS_SECONDARY_TO_PRIMARY: dict[str, str] = {
    "GOOG": "GOOGL",
    "BRK-A": "BRK-B",
    "BRK.A": "BRK-B",
    "BRK.B": "BRK-B",
    "FOX": "FOXA",
    "NWS": "NWSA",
}
SECONDARY_DUAL_CLASS_TICKERS: frozenset[str] = frozenset({"GOOG", "BRK-A", "BRK.A", "FOX", "NWS"})

# Large / heterogeneous L2 Industry Groups that expand to selective L3 sub-industries
SMART_EXPAND_L2_CODES: frozenset[str] = frozenset({
    "1510",
    "2010",
    "2550",
    "3510",
    "3520",
    "4020",
    "4510",
    "4520",
    "4530",
    "5020",
    "5510",
})


def get_canonical_issuer(symbol: str) -> str:
    """Return canonical primary issuer ticker (e.g., GOOG -> GOOGL, BRK-A -> BRK-B)."""
    sym = str(symbol or "").strip().upper()
    return DUAL_CLASS_SECONDARY_TO_PRIMARY.get(sym, sym)


def is_secondary_dual_class(symbol: str) -> bool:
    """True for secondary dual-class tickers excluded from new-entry universes."""
    return str(symbol or "").strip().upper() in SECONDARY_DUAL_CLASS_TICKERS


@dataclass(slots=True)
class TickerTaxonomyMeta:
    """3-level GICS L1/L2 + selective L3 smart taxonomy metadata (SSOT v2.0.0)."""

    gics_sector_etf: str
    gics_sector_code: str
    industry_group: str
    sub_industry: str
    benchmark_etf: str | None = None
    etf_chain: tuple[str, ...] = ()
    label_ko: str = ""
    label_en: str = ""
    industry_group_ko: str = ""
    industry_group_en: str = ""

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

# Runtime dynamic GICS sector & 3-level taxonomy maps populated from stock-api sector_taxonomy.json v2.0.0
DYNAMIC_TICKER_GICS_SECTOR_MAP: dict[str, str] = {}
DYNAMIC_TICKER_TAXONOMY: dict[str, TickerTaxonomyMeta] = {}

TAXONOMY_LABELS_KO: dict[str, str] = {
    # L1 Sectors
    "10": "에너지", "XLE": "에너지",
    "15": "소재", "XLB": "소재",
    "20": "산업재", "XLI": "산업재",
    "25": "임의소비재", "XLY": "임의소비재",
    "30": "필수소비재", "XLP": "필수소비재",
    "35": "헬스케어", "XLV": "헬스케어",
    "40": "금융", "XLF": "금융",
    "45": "정보기술", "XLK": "정보기술",
    "50": "커뮤니케이션 서비스", "XLC": "커뮤니케이션 서비스",
    "55": "유틸리티", "XLU": "유틸리티",
    "60": "부동산", "XLRE": "부동산",
    # L2 Industry Groups
    "1010": "에너지",
    "1510": "소재",
    "2010": "자본재",
    "2020": "상업·전문서비스",
    "2030": "운송",
    "2510": "자동차·부품",
    "2520": "내구소비재·의류",
    "2530": "소비자서비스",
    "2550": "임의소비재 유통·소매",
    "3010": "필수소비재 유통·소매",
    "3020": "식품·음료·담배",
    "3030": "가정·개인용품",
    "3510": "헬스케어 장비·서비스",
    "3520": "제약·바이오·생명과학",
    "4010": "은행",
    "4020": "금융서비스",
    "4030": "보험",
    "4510": "소프트웨어·서비스",
    "4520": "기술하드웨어·장비",
    "4530": "반도체·반도체장비",
    "5010": "통신서비스",
    "5020": "미디어·엔터테인먼트",
    "5510": "유틸리티",
    "6010": "리츠 (Equity REITs)",
    "6020": "부동산 관리·개발",
    # L3 Selective Sub-Industries
    "1510_chem": "화학·산업가스",
    "1510_metals": "금속·광업",
    "1510_bldg_pkg": "건자재·포장",
    "2010_aero_def": "방산·우주항공",
    "2010_elec_grid": "전력기기·그리드",
    "2010_machinery": "기계·산업장비",
    "2550_ecom": "이커머스·온라인플랫폼",
    "2550_specialty": "전문·홈리테일",
    "3510_medtech": "의료기기·진단",
    "3510_services": "헬스케어 서비스·보험",
    "3520_pharma": "대형 제약",
    "3520_biotech": "바이오테크",
    "3520_lifesci": "생명과학 도구·CRO",
    "4020_am_holding": "자산운용·지주사",
    "4020_payments": "결제·핀테크",
    "4020_ib_broker": "투자은행·증권",
    "4020_exch_data": "거래소·금융데이터",
    "4020_crypto": "크립토·디지털자산",
    "4510_infra": "클라우드·인프라 SW",
    "4510_app": "엔터프라이즈 SaaS",
    "4510_cyber": "사이버보안",
    "4510_itserv": "IT 서비스·컨설팅",
    "4520_consumer": "컨슈머 디바이스",
    "4520_server_net": "AI 서버·네트워킹",
    "4520_comp_inst": "전자부품·계측장비",
    "4530_ai_fabless": "AI·데이터센터 팹리스",
    "4530_foundry": "파운드리 (반도체 수탁생산)",
    "4530_equip": "반도체 장비·소재·EDA",
    "4530_memory": "메모리·스토리지 반도체",
    "4530_analog_rf": "아날로그·RF·전력반도체",
    "5020_platform_ads": "빅테크 플랫폼·디지털광고",
    "5020_media_game": "미디어·스트리밍·게임",
    "5510_reg": "규제 유틸리티",
    "5510_ipp": "독립발전·원전 전력망 (IPP)",
    # Legacy sub-industry ETFs
    "SMH": "반도체 ETF",
    "IGV": "소프트웨어 ETF",
    "XBI": "바이오테크 ETF",
    "KRE": "지역은행 ETF",
}

TAXONOMY_LABELS_EN: dict[str, str] = {
    "10": "Energy", "XLE": "Energy",
    "15": "Materials", "XLB": "Materials",
    "20": "Industrials", "XLI": "Industrials",
    "25": "Consumer Discretionary", "XLY": "Consumer Discretionary",
    "30": "Consumer Staples", "XLP": "Consumer Staples",
    "35": "Health Care", "XLV": "Health Care",
    "40": "Financials", "XLF": "Financials",
    "45": "Information Technology", "XLK": "Information Technology",
    "50": "Communication Services", "XLC": "Communication Services",
    "55": "Utilities", "XLU": "Utilities",
    "60": "Real Estate", "XLRE": "Real Estate",
    "4510": "Software & Services",
    "4520": "Technology Hardware & Equipment",
    "4530": "Semiconductors & Semiconductor Equipment",
    "4530_ai_fabless": "AI & Data Center Logic Semiconductors",
    "4530_foundry": "Semiconductor Foundries",
    "4530_equip": "Semiconductor Equipment, Materials & EDA",
    "4530_memory": "Memory & Storage Semiconductors",
    "4530_analog_rf": "Analog, RF & Power Semiconductors",
    "4510_infra": "Cloud & Infrastructure Software",
    "4510_app": "Enterprise Application Software",
    "4510_cyber": "Cybersecurity",
    "4510_itserv": "IT Services & Consulting",
    "4520_consumer": "Consumer Tech Devices",
    "4520_server_net": "AI Servers & Networking",
    "4520_comp_inst": "Electronic Components & Instruments",
    "5020": "Media & Entertainment",
    "5020_platform_ads": "Big Tech Platforms & Digital Advertising",
    "5020_media_game": "Media, Streaming & Gaming",
    "2010": "Capital Goods",
    "2010_aero_def": "Aerospace, Defense & Space",
    "2010_elec_grid": "Electrical Equipment & Power Grid",
    "2010_machinery": "Machinery & Industrial Equipment",
    "2550_ecom": "E-Commerce & Online Marketplaces",
    "2550_specialty": "Specialty & Home Retail",
    "3520_pharma": "Large-Cap Pharmaceuticals",
    "3520_biotech": "Biotechnology",
    "3520_lifesci": "Life Sciences Tools & Services",
    "4020_am_holding": "Asset Management & Holdings",
    "4020_payments": "Payments & Fintech",
    "4020_ib_broker": "Investment Banking & Brokerage",
    "4020_exch_data": "Exchanges & Financial Data",
    "4020_crypto": "Crypto & Digital Assets",
    "5510_reg": "Regulated Utilities",
    "5510_ipp": "Independent Power Producers & Nuclear Grid",
}


def _mk_meta(
    l1_code: str,
    l2_code: str,
    l3_code: str,
    bench: str | None = None,
    chain: tuple[str, ...] = (),
) -> TickerTaxonomyMeta:
    etf = GICS_CODE_TO_SPDR_ETF.get(l1_code, "XLK")
    return TickerTaxonomyMeta(
        gics_sector_etf=etf,
        gics_sector_code=l1_code,
        industry_group=l2_code,
        sub_industry=l3_code,
        benchmark_etf=bench or etf,
        etf_chain=chain or (bench or etf, etf),
        label_ko=TAXONOMY_LABELS_KO.get(l3_code) or TAXONOMY_LABELS_KO.get(l2_code, l3_code),
        label_en=TAXONOMY_LABELS_EN.get(l3_code) or TAXONOMY_LABELS_EN.get(l2_code, l3_code),
        industry_group_ko=TAXONOMY_LABELS_KO.get(l2_code, l2_code),
        industry_group_en=TAXONOMY_LABELS_EN.get(l2_code, l2_code),
    )


# Built-in offline fallback for core seed / held / test tickers when sector_taxonomy.json is not yet loaded
BUILTIN_TICKER_TAXONOMY_FALLBACK: dict[str, TickerTaxonomyMeta] = {
    # 4530 Semiconductors
    **{t: _mk_meta("45", "4530", "4530_ai_fabless", "SOXX", ("SOXX", "SMH", "XLK")) for t in ("NVDA", "AVGO", "AMD", "ARM", "INTC", "QCOM", "MRVL", "ALAB", "CRDO")},
    **{t: _mk_meta("45", "4530", "4530_foundry", "SMH", ("SMH", "SOXX", "XLK")) for t in ("TSM", "UMC", "GFS")},
    **{t: _mk_meta("45", "4530", "4530_equip", "SOXX", ("SOXX", "SMH", "XLK")) for t in ("ASML", "AMAT", "LRCX", "KLAC", "ENTG", "SNPS", "CDNS")},
    **{t: _mk_meta("45", "4530", "4530_memory", "SOXX", ("SOXX", "SMH", "XLK")) for t in ("MU", "WDC", "STX", "SNDK")},
    **{t: _mk_meta("45", "4530", "4530_analog_rf", "SOXX", ("SOXX", "SMH", "XLK")) for t in ("TXN", "ADI", "NXPI", "ON", "MCHP", "MPWR")},
    # 4510 Software & Services
    **{t: _mk_meta("45", "4510", "4510_infra", "IGV", ("IGV", "XLK", "QQQ")) for t in ("MSFT", "ORCL", "PLTR", "ANT", "DDOG", "SNOW", "MDB", "NET", "IONQ")},
    **{t: _mk_meta("45", "4510", "4510_app", "IGV", ("IGV", "XLK", "QQQ")) for t in ("CRM", "NOW", "ADBE", "APP", "INTU", "ADSK", "WDAY", "TEAM", "HUBS")},
    **{t: _mk_meta("45", "4510", "4510_cyber", "CIBR", ("CIBR", "IGV", "XLK")) for t in ("CRWD", "PANW", "FTNT", "ZS", "OKTA", "BB")},
    **{t: _mk_meta("45", "4510", "4510_itserv", "XLK", ("XLK", "IGV", "SPY")) for t in ("ACN", "IBM", "BR")},
    # 4520 Hardware & Equipment
    **{t: _mk_meta("45", "4520", "4520_consumer", "XLK", ("XLK", "VGT", "QQQ")) for t in ("AAPL", "HPQ")},
    **{t: _mk_meta("45", "4520", "4520_server_net", "XLK", ("XLK", "VGT", "QQQ")) for t in ("ANET", "CSCO", "DELL", "SMCI", "HPE", "CIEN", "NTAP", "PSTG")},
    **{t: _mk_meta("45", "4520", "4520_comp_inst", "XLK", ("XLK", "VGT", "SPY")) for t in ("COHR", "APH", "TEL", "GLW", "KEYS", "LITE")},
    # 50 Communication Services
    **{t: _mk_meta("50", "5020", "5020_platform_ads", "FDN", ("FDN", "XLC", "QQQ")) for t in ("META", "GOOGL", "GOOG", "RDDT", "TTD", "PINS", "SNAP")},
    **{t: _mk_meta("50", "5020", "5020_media_game", "XLC", ("XLC", "FDN", "QQQ")) for t in ("NFLX", "DIS", "SPOT", "TTWO", "EA", "RBLX", "FOXA", "FOX", "NWSA", "NWS")},
    **{t: _mk_meta("50", "5010", "5010", "XLC", ("XLC", "SPY")) for t in ("TMUS", "T", "VZ", "CMCSA", "CHTR")},
    # 25 Consumer Discretionary
    **{t: _mk_meta("25", "2550", "2550_ecom", "FDN", ("FDN", "XLY", "XRT")) for t in ("AMZN", "PDD", "MELI", "BABA", "JD", "DASH")},
    **{t: _mk_meta("25", "2550", "2550_specialty", "XRT", ("XRT", "XLY", "SPY")) for t in ("HD", "LOW", "TJX", "ORLY", "AZO", "ROST")},
    **{t: _mk_meta("25", "2510", "2510", "XLY", ("XLY", "QQQ")) for t in ("TSLA", "GM", "F", "RIVN")},
    **{t: _mk_meta("25", "2530", "2530", "XLY", ("XLY", "SPY")) for t in ("MCD", "SBUX", "BKNG", "ABNB", "MAR", "CMG")},
    # 30 Consumer Staples
    **{t: _mk_meta("30", "3010", "3010", "XLP", ("XLP", "XRT", "SPY")) for t in ("COST", "WMT", "TGT", "KR")},
    **{t: _mk_meta("30", "3020", "3020", "XLP", ("XLP", "SPY")) for t in ("KO", "PEP", "PM", "MO", "MNST")},
    **{t: _mk_meta("30", "3030", "3030", "XLP", ("XLP", "SPY")) for t in ("PG", "CL", "KMB")},
    # 20 Industrials
    **{t: _mk_meta("20", "2010", "2010_aero_def", "ITA", ("ITA", "XLI", "SPY")) for t in ("GE", "RTX", "LMT", "NOC", "GD", "BA", "AXON", "LHX", "TDG", "HWM", "RKLB")},
    **{t: _mk_meta("20", "2010", "2010_elec_grid", "XLI", ("XLI", "SPY")) for t in ("GEV", "ETN", "VRT", "PWR", "EMR")},
    **{t: _mk_meta("20", "2010", "2010_machinery", "XLI", ("XLI", "SPY")) for t in ("CAT", "DE", "HON", "PH", "ITW", "URI")},
    **{t: _mk_meta("20", "2030", "2030", "XLI", ("JETS", "XLI", "SPY")) for t in ("UBER", "UNP", "UPS", "FDX", "CSX")},
    **{t: _mk_meta("20", "2020", "2020", "XLI", ("XLI", "SPY")) for t in ("CPRT", "WM", "RSG", "CTAS", "ADP")},
    # 35 Health Care
    **{t: _mk_meta("35", "3520", "3520_pharma", "XLV", ("XLV", "SPY")) for t in ("LLY", "ABBV", "JNJ", "MRK", "PFE", "AZN", "NVO", "BMY")},
    **{t: _mk_meta("35", "3520", "3520_biotech", "XBI", ("XBI", "XLV", "SPY")) for t in ("AMGN", "GILD", "VRTX", "REGN")},
    **{t: _mk_meta("35", "3520", "3520_lifesci", "XLV", ("XLV", "XBI", "SPY")) for t in ("TMO", "DHR")},
    **{t: _mk_meta("35", "3510", "3510_medtech", "IHI", ("IHI", "XLV", "SPY")) for t in ("ISRG", "ABT", "MDT", "SYK", "BSX", "EW")},
    **{t: _mk_meta("35", "3510", "3510_services", "XLV", ("XLV", "SPY")) for t in ("UNH", "HCA", "CI", "ELV", "CVS", "MCK")},
    # 40 Financials
    **{t: _mk_meta("40", "4010", "4010", "KBE", ("KBE", "KRE", "XLF")) for t in ("JPM", "BAC", "WFC", "C", "USB", "PNC")},
    **{t: _mk_meta("40", "4020", "4020_ib_broker", "XLF", ("XLF", "SPY")) for t in ("GS", "MS", "SCHW", "HOOD")},
    **{t: _mk_meta("40", "4020", "4020_am_holding", "XLF", ("XLF", "SPY")) for t in ("BRK-B", "BRK-A", "BLK", "APO", "BX", "KKR", "ARES")},
    **{t: _mk_meta("40", "4020", "4020_payments", "FINX", ("FINX", "XLF", "SPY")) for t in ("V", "MA", "AXP", "PYPL", "SQ", "XYZ", "FI", "FISV", "SOFI", "AFRM")},
    **{t: _mk_meta("40", "4020", "4020_exch_data", "XLF", ("XLF", "SPY")) for t in ("ICE", "CME", "SPGI", "MCO")},
    **{t: _mk_meta("40", "4020", "4020_crypto", "FINX", ("FINX", "XLF", "SPY")) for t in ("COIN", "MARA", "RIOT", "CLSK")},
    **{t: _mk_meta("40", "4030", "4030", "XLF", ("XLF", "SPY")) for t in ("CB", "PGR", "TRV", "ALL")},
    # 10 Energy, 15 Materials, 55 Utilities, 60 Real Estate
    **{t: _mk_meta("10", "1010", "1010", "XLE", ("XOP", "XLE", "SPY")) for t in ("XOM", "CVX", "SLB", "COP", "EOG", "MPC", "PSX", "VLO", "OXY", "CCJ")},
    **{t: _mk_meta("15", "1510", "1510_chem", "XLB", ("XLB", "SPY")) for t in ("LIN", "APD", "ECL", "SHW")},
    **{t: _mk_meta("15", "1510", "1510_metals", "GDX", ("GDX", "XLB", "SPY")) for t in ("FCX", "NEM", "NUE", "STLD", "GOLD", "WPM")},
    **{t: _mk_meta("55", "5510", "5510_ipp", "URA", ("URA", "XLU", "SPY")) for t in ("CEG", "VST", "TLN", "NRG", "OKLO", "SMR")},
    **{t: _mk_meta("55", "5510", "5510_reg", "XLU", ("XLU", "SPY")) for t in ("NEE", "SO", "DUK", "PCG", "AEP", "EXC", "SRE", "D")},
    **{t: _mk_meta("60", "6010", "6010", "XLRE", ("XLRE", "SPY")) for t in ("PLD", "AMT", "EQIX", "WELL", "O", "SPG", "DLR")},
}


def normalize_gics_sector_code(raw_sector: str | None) -> str | None:
    """Normalize a raw GICS numeric code/name, Yahoo/FMP sector name, or SPDR ETF symbol to one of the 11 GICS ETFs."""
    if not raw_sector:
        return None
    cleaned = str(raw_sector).strip()
    if not cleaned:
        return None
    if cleaned in GICS_CODE_TO_SPDR_ETF:
        return GICS_CODE_TO_SPDR_ETF[cleaned]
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


def register_sector_taxonomy(
    payload_or_mapping: dict[str, Any] | None,
    *,
    clear_existing: bool = False,
) -> int:
    """Register 3-level GICS L1/L2 + selective L3 taxonomy from stock-api sector_taxonomy.json v2.0.0 or ticker_meta.

    Accepts:
      - Full sector_taxonomy.json v2.0.0 payload (`{"schema_version": "2.0.0", "tickers": {...}, ...}`)
      - Full market_summary.json payload (`{"metadata": {"ticker_meta": {...}}}`)
      - Direct ticker -> metadata dict (`{"NVDA": {"gics_sector": "45", "industry_group": "4530", ...}}`)
    """
    if clear_existing:
        DYNAMIC_TICKER_TAXONOMY.clear()
        DYNAMIC_TICKER_GICS_SECTOR_MAP.clear()
    if not isinstance(payload_or_mapping, dict) or not payload_or_mapping:
        return 0

    # Sync hierarchy & sub-sector labels when full v2.0.0 payload is provided
    hierarchy = payload_or_mapping.get("hierarchy")
    if isinstance(hierarchy, dict):
        for group_key in ("sectors", "industry_groups"):
            grp = hierarchy.get(group_key)
            if isinstance(grp, dict):
                for code, entry in grp.items():
                    if not isinstance(entry, dict):
                        continue
                    c = str(code).strip()
                    if entry.get("name_ko"):
                        TAXONOMY_LABELS_KO[c] = str(entry["name_ko"]).strip()
                    if entry.get("name_en"):
                        TAXONOMY_LABELS_EN[c] = str(entry["name_en"]).strip()
    sub_sectors = payload_or_mapping.get("sub_sectors")
    if isinstance(sub_sectors, dict):
        for code, entry in sub_sectors.items():
            if not isinstance(entry, dict):
                continue
            c = str(code).strip()
            if entry.get("name_ko"):
                TAXONOMY_LABELS_KO[c] = str(entry["name_ko"]).strip()
            if entry.get("name_en"):
                TAXONOMY_LABELS_EN[c] = str(entry["name_en"]).strip()

    tickers_map: dict[str, Any] | None = None
    if isinstance(payload_or_mapping.get("tickers"), dict):
        tickers_map = payload_or_mapping["tickers"]
    elif isinstance(payload_or_mapping.get("metadata"), dict) and isinstance(
        payload_or_mapping["metadata"].get("ticker_meta"), dict
    ):
        tickers_map = payload_or_mapping["metadata"]["ticker_meta"]
    else:
        tickers_map = payload_or_mapping

    if not tickers_map:
        return 0

    gics_for_dynamic: dict[str, str] = {}
    registered = 0
    for raw_sym, entry in tickers_map.items():
        if not isinstance(entry, dict):
            continue
        sym = str(raw_sym or "").strip().upper()
        if not sym:
            continue
        raw_l1 = entry.get("gics_sector") or entry.get("gics_sector_code") or entry.get("gics_sector_etf") or entry.get("sector")
        etf = normalize_gics_sector_code(str(raw_l1) if raw_l1 is not None else None)
        l1_code = str(entry.get("gics_sector") or entry.get("gics_sector_code") or "").strip()
        if l1_code not in GICS_CODE_TO_SPDR_ETF:
            l1_code = SPDR_ETF_TO_GICS_CODE.get(etf or "", "")
        if not etf and l1_code in GICS_CODE_TO_SPDR_ETF:
            etf = GICS_CODE_TO_SPDR_ETF[l1_code]
        if not etf:
            continue

        ig = str(entry.get("industry_group") or "").strip()
        sub = str(entry.get("sub_industry") or entry.get("sub_sector") or ig).strip()
        if not ig and sub:
            ig = sub.split("_", 1)[0]
        raw_chain = entry.get("etf_chain")
        chain = tuple(str(x).strip().upper() for x in raw_chain if str(x).strip()) if isinstance(raw_chain, (list, tuple)) else ()
        bench = str(entry.get("benchmark_etf") or (chain[0] if chain else etf)).strip().upper() or etf

        label_ko = str(
            entry.get("sub_industry_ko")
            or entry.get("sub_sector_ko")
            or TAXONOMY_LABELS_KO.get(sub)
            or entry.get("industry_group_ko")
            or TAXONOMY_LABELS_KO.get(ig)
            or entry.get("gics_sector_ko")
            or TAXONOMY_LABELS_KO.get(etf, "")
        ).strip()
        label_en = str(
            entry.get("sub_industry_en")
            or entry.get("sub_sector_en")
            or TAXONOMY_LABELS_EN.get(sub)
            or entry.get("industry_group_en")
            or TAXONOMY_LABELS_EN.get(ig)
            or entry.get("gics_sector_en")
            or TAXONOMY_LABELS_EN.get(etf, "")
        ).strip()
        ig_ko = str(entry.get("industry_group_ko") or TAXONOMY_LABELS_KO.get(ig) or label_ko).strip()
        ig_en = str(entry.get("industry_group_en") or TAXONOMY_LABELS_EN.get(ig) or label_en).strip()

        if sub and label_ko and sub not in TAXONOMY_LABELS_KO:
            TAXONOMY_LABELS_KO[sub] = label_ko
        if sub and label_en and sub not in TAXONOMY_LABELS_EN:
            TAXONOMY_LABELS_EN[sub] = label_en
        if ig and ig_ko and ig not in TAXONOMY_LABELS_KO:
            TAXONOMY_LABELS_KO[ig] = ig_ko
        if ig and ig_en and ig not in TAXONOMY_LABELS_EN:
            TAXONOMY_LABELS_EN[ig] = ig_en

        # Respect curated TICKER_GICS_SECTOR_MAP if present for backward compatibility
        eff_etf = TICKER_GICS_SECTOR_MAP.get(sym, etf)
        eff_l1 = SPDR_ETF_TO_GICS_CODE.get(eff_etf, l1_code)
        DYNAMIC_TICKER_TAXONOMY[sym] = TickerTaxonomyMeta(
            gics_sector_etf=eff_etf,
            gics_sector_code=eff_l1,
            industry_group=ig,
            sub_industry=sub,
            benchmark_etf=bench,
            etf_chain=chain,
            label_ko=label_ko,
            label_en=label_en,
            industry_group_ko=ig_ko,
            industry_group_en=ig_en,
        )
        gics_for_dynamic[sym] = etf
        registered += 1

    if gics_for_dynamic:
        register_dynamic_gics_sectors(gics_for_dynamic, clear_existing=False)
    return registered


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


def get_ticker_taxonomy(symbol: str) -> TickerTaxonomyMeta | None:
    """Return 3-level TickerTaxonomyMeta from dynamic SSOT registry or offline built-in fallback."""
    sym = str(symbol or "").strip().upper()
    if not sym:
        return None
    meta = DYNAMIC_TICKER_TAXONOMY.get(sym) or BUILTIN_TICKER_TAXONOMY_FALLBACK.get(sym)
    if meta is not None:
        return meta
    canon = get_canonical_issuer(sym)
    if canon != sym:
        return DYNAMIC_TICKER_TAXONOMY.get(canon) or BUILTIN_TICKER_TAXONOMY_FALLBACK.get(canon)
    return None


def get_gics_sector(symbol: str) -> str | None:
    sym = str(symbol or "").strip().upper()
    if not sym:
        return None
    direct = TICKER_GICS_SECTOR_MAP.get(sym) or DYNAMIC_TICKER_GICS_SECTOR_MAP.get(sym)
    if direct:
        return direct
    meta = get_ticker_taxonomy(sym)
    return meta.gics_sector_etf if meta is not None else None


get_ticker_gics_sector = get_gics_sector


def get_industry_group(symbol: str) -> str | None:
    """Return GICS L2 industry group code (e.g., '4530', '4510', '2010') when available."""
    sym = str(symbol or "").strip().upper()
    if not sym or sym in GICS_SECTOR_ETFS or sym in SUB_INDUSTRY_ETFS or is_leveraged_etf(sym) or is_inverse_etf(sym):
        return None
    meta = get_ticker_taxonomy(sym)
    return (meta.industry_group or None) if meta is not None else None


def get_sub_industry(symbol: str) -> str | None:
    """Return selective L3 sub-industry leaf code (or legacy ETF sub-industry tag for ETFs/tests)."""
    sym = str(symbol or "").strip().upper()
    if not sym:
        return None
    if sym in SUB_INDUSTRY_ETFS or is_leveraged_etf(sym) or is_inverse_etf(sym) or sym in ("SOXX", "NVDL"):
        return TICKER_SUB_INDUSTRY_MAP.get(sym)
    meta = get_ticker_taxonomy(sym)
    if meta is not None and meta.sub_industry:
        return meta.sub_industry
    return TICKER_SUB_INDUSTRY_MAP.get(sym)


def get_smart_group(
    symbol: str,
    *,
    expand_l2_codes: set[str] | frozenset[str] | None = None,
) -> str | None:
    """Return smart classification group: L3 leaf for large split L2 groups, L2 code for compact groups."""
    sym = str(symbol or "").strip().upper()
    if not sym:
        return None
    if sym in SUB_INDUSTRY_ETFS or is_leveraged_etf(sym) or is_inverse_etf(sym):
        return TICKER_SUB_INDUSTRY_MAP.get(sym)
    meta = get_ticker_taxonomy(sym)
    if meta is not None:
        exp = expand_l2_codes if expand_l2_codes is not None else SMART_EXPAND_L2_CODES
        if meta.industry_group in exp and meta.sub_industry:
            return meta.sub_industry
        return meta.industry_group or meta.sub_industry or meta.gics_sector_etf
    return get_sub_industry(sym) or get_gics_sector(sym)


def get_taxonomy_label(code_or_symbol: str, lang: str = "ko") -> str:
    """Return human-readable Korean or English label for an L1/L2/L3 code or ticker symbol."""
    key = str(code_or_symbol or "").strip()
    if not key:
        return ""
    table = TAXONOMY_LABELS_EN if str(lang or "ko").strip().lower().startswith("en") else TAXONOMY_LABELS_KO
    if key in table:
        return table[key]
    upper = key.upper()
    if upper in table:
        return table[upper]
    meta = get_ticker_taxonomy(upper)
    if meta is not None:
        if str(lang or "ko").strip().lower().startswith("en"):
            return meta.label_en or meta.industry_group_en or GICS_SECTOR_ETFS.get(meta.gics_sector_etf, upper)
        return meta.label_ko or meta.industry_group_ko or TAXONOMY_LABELS_KO.get(meta.gics_sector_etf, upper)
    sec = get_gics_sector(upper)
    if sec and sec in table:
        return table[sec]
    return GICS_SECTOR_ETFS.get(upper, key)


_AVAILABLE_THEME_ETFS: frozenset[str] = frozenset({
    "SMH", "SOXX", "IGV", "XBI", "KRE", "CIBR", "FDN", "ITA", "URA", "XRT",
    "XOP", "XHB", "GDX", "IHI", "KBE", "JETS", "FINX", "VGT", "QQQ", "SPY",
}) | frozenset(GICS_SECTOR_ETFS.keys())


def get_benchmark_etf(symbol: str) -> str | None:
    """Return the most specific available thematic/sector benchmark ETF from taxonomy etf_chain."""
    sym = str(symbol or "").strip().upper()
    if not sym:
        return None
    meta = get_ticker_taxonomy(sym)
    if meta is not None:
        for cand in meta.etf_chain:
            if cand in _AVAILABLE_THEME_ETFS:
                return cand
        if meta.benchmark_etf:
            return meta.benchmark_etf
        return meta.gics_sector_etf
    return get_gics_sector(sym)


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
    sub = get_sub_industry(sym) or ""
    ig = get_industry_group(sym) or ""
    if (
        get_gics_sector(sym) == "XLK"
        or ig in ("4510", "4520", "4530")
        or sub in ("SMH", "IGV")
        or sub.startswith(("4510_", "4520_", "4530_"))
    ):
        return 1.0
    if sub == "5020_platform_ads":
        return 0.80
    if sub == "2550_ecom":
        return 0.60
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
        if s and not is_secondary_dual_class(s) and s not in seen:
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
