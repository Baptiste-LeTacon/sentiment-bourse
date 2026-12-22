"""Large US companies and the names under which the press writes about them.

The list follows the S&P 100 as it stood in early 2015, minus companies that no
longer have a price history on Yahoo Finance (bought or delisted since) and a few
whose history was broken by mergers (Dow, DuPont). That is a survivorship bias:
the README says what it can and cannot distort.

Names that are also everyday words (target, visa, gap...) only count when a legal
form follows them, as in "target corp".
"""

SUFFIXES = {
    "inc",
    "incorporated",
    "corp",
    "corporation",
    "co",
    "company",
    "companies",
    "group",
    "plc",
    "ltd",
    "llc",
    "holdings",
    "holding",
    "nv",
    "sa",
    "ag",
    "stores",
}

ALIASES: dict[str, list[str]] = {
    "AAPL": ["apple"],
    "ABBV": ["abbvie"],
    "ABT": ["abbott laboratories", "abbott labs"],
    "ACN": ["accenture"],
    "AIG": ["american international", "aig"],
    "ALL": ["allstate"],
    "AMGN": ["amgen"],
    "AMZN": ["amazon", "amazoncom", "amazon com"],
    "APA": ["apache corp", "apache corporation", "apa corp"],
    "AXP": ["american express"],
    "BA": ["boeing"],
    "BAC": ["bank of america", "bank of america merrill lynch"],
    "BAX": ["baxter international"],
    "BIIB": ["biogen", "biogen idec"],
    "BNY": ["bank of new york mellon", "bny mellon"],
    "BMY": ["bristol myers squibb", "bristol myers"],
    "BRK-B": ["berkshire hathaway"],
    "C": ["citigroup", "citibank", "citi"],
    "CAT": ["caterpillar"],
    "CL": ["colgate palmolive"],
    "CMCSA": ["comcast"],
    "COF": ["capital one", "capital one financial"],
    "COP": ["conocophillips"],
    "COST": ["costco", "costco wholesale"],
    "CSCO": ["cisco", "cisco systems"],
    "CVS": ["cvs", "cvs health", "cvs caremark"],
    "CVX": ["chevron"],
    "DIS": ["walt disney", "disney"],
    "DVN": ["devon energy"],
    "EBAY": ["ebay"],
    "EMR": ["emerson electric"],
    "EXC": ["exelon"],
    "F": ["ford motor"],
    "FCX": ["freeport mcmoran"],
    "FDX": ["fedex"],
    "GD": ["general dynamics"],
    "GE": ["general electric"],
    "GILD": ["gilead", "gilead sciences"],
    "GM": ["general motors"],
    "GOOGL": ["google", "alphabet"],
    "GS": ["goldman sachs", "goldman"],
    "HAL": ["halliburton"],
    "HD": ["home depot"],
    "HON": ["honeywell", "honeywell international"],
    "HPQ": ["hewlett packard", "hp inc"],
    "IBM": ["ibm", "international business machines"],
    "INTC": ["intel"],
    "JNJ": ["johnson johnson"],
    "JPM": ["jpmorgan", "jpmorgan chase", "jp morgan", "jp morgan chase"],
    "KO": ["coca cola"],
    "LLY": ["eli lilly"],
    "LMT": ["lockheed martin", "lockheed"],
    "LOW": ["lowe's", "lowes"],
    "MA": ["mastercard"],
    "MCD": ["mcdonald's", "mcdonalds", "mcdonald corp"],
    "MDLZ": ["mondelez", "mondelez international"],
    "MDT": ["medtronic"],
    "MET": ["metlife"],
    "META": ["facebook", "meta platforms"],
    "MMM": ["3m"],
    "MO": ["altria"],
    "MRK": ["merck"],
    "MS": ["morgan stanley"],
    "MSFT": ["microsoft"],
    "NKE": ["nike"],
    "NOV": ["national oilwell varco"],
    "NSC": ["norfolk southern"],
    "ORCL": ["oracle"],
    "OXY": ["occidental petroleum"],
    "PEP": ["pepsico", "pepsi"],
    "PFE": ["pfizer"],
    "PG": ["procter gamble"],
    "PM": ["philip morris international"],
    "QCOM": ["qualcomm"],
    "RTX": ["united technologies", "raytheon technologies", "rtx corp"],
    "SBUX": ["starbucks"],
    "SLB": ["schlumberger"],
    "SO": ["southern company"],
    "SPG": ["simon property"],
    "T": ["at t", "att"],
    "TGT": ["target corp", "target corporation"],
    "TXN": ["texas instruments"],
    "UNH": ["unitedhealth", "unitedhealthcare"],
    "UNP": ["union pacific"],
    "UPS": ["united parcel service", "ups"],
    "USB": ["us bancorp"],
    "V": ["visa inc"],
    "VZ": ["verizon", "verizon communications", "verizon wireless"],
    "WFC": ["wells fargo"],
    "WMT": ["walmart", "wal mart", "wal-mart"],
    "XOM": ["exxon", "exxonmobil", "exxon mobil"],
}

TICKERS = sorted(ALIASES)

_LOOKUP = {name: ticker for ticker, names in ALIASES.items() for name in names}


def ticker_of(organisation: str) -> str | None:
    """Ticker for an organisation name as GDELT writes it, or None.

    The full name is tried first, then trailing legal forms are removed one by one,
    so "procter gamble co" and "exxon mobil corp" both resolve.
    """
    words = organisation.strip().lower().split()
    while words:
        ticker = _LOOKUP.get(" ".join(words))
        if ticker:
            return ticker
        if words[-1] not in SUFFIXES:
            return None
        words.pop()
    return None
