"""Render the offline daily coverage map using only audit counts and dates."""

from html import escape
from pathlib import Path

FUTURES = {
    "Indices": {"NQ": "Nasdaq-100", "ES": "S&P 500", "YM": "Dow Jones"},
    "Rates": {"ZT": "2Y Treasury", "ZN": "10Y Treasury", "ZB": "Treasury bond"},
    "Energy": {"CL": "WTI crude", "NG": "Natural gas"},
    "Metals": {"GC": "Gold", "SI": "Silver", "HG": "Copper"},
    "Grains": {"ZC": "Corn", "ZW": "Wheat", "ZS": "Soybeans"},
    "Livestock": {"LE": "Live cattle", "HE": "Lean hogs"},
    "Currencies": {"6E": "Euro", "6J": "Japanese yen", "6A": "Australian dollar", "6C": "Canadian dollar"},
    "Crypto": {"BTC": "Bitcoin futures"},
}
FUNDS = {
    "Equities": {"QQQ": "Nasdaq-100", "SPY": "S&P 500", "IWM": "Russell 2000", "EFA": "Developed ex-US & Canada", "EEM": "Emerging markets"},
    "Sectors": {"SMH": "Semiconductors", "KRE": "Regional banks", "XLU": "Utilities", "VNQ": "Real estate"},
    "Bonds": {"IEF": "7–10Y Treasury", "TLT": "20+Y Treasury", "HYG": "High yield", "LQD": "Investment grade"},
    "Currency": {"UUP": "US dollar", "FXY": "Japanese yen"},
    "Resources": {"GLD": "Gold", "SLV": "Silver", "USO": "Oil", "UNG": "Natural gas", "DBA": "Agriculture"},
}


def render_map(summary, destination: Path):
    feeds = [
        ("GLBX.MDP3", "Futures", FUTURES),
        ("XNAS.ITCH", "Nasdaq ETFs", FUNDS),
        ("EQUS.SUMMARY", "Consolidated ETFs", FUNDS),
    ]
    tabs, panels = [], []
    for i, (feed, title, groups) in enumerate(feeds):
        selected = summary[summary.dataset == feed]
        lookup = {r.symbol.removesuffix(".v.0"): r for r in selected.itertuples()}
        if set(lookup) != {code for group in groups.values() for code in group}:
            raise ValueError(f"Update coverage map groups for {feed}")
        tabs.append(f'<input type="radio" name="feed" id="f{i}" {"checked" if not i else ""}>'
                    f'<label for="f{i}">{title}</label>')
        panels.append(f'<section class="f{i}"><header><b>{feed}</b> · {len(lookup)} instruments'
                      f' · {selected.bars.sum():,} bars · through {selected["last"].max()}</header>')
        for category, instruments in groups.items():
            panels.append(f'<div class="row"><h2>{category}</h2><div class="tiles">')
            for symbol, label in instruments.items():
                r = lookup[symbol]
                shade = min(1, r.bars / 5200)
                color = f"hsl({218 - 48 * shade:.0f} 50% {22 + 7 * shade:.0f}%)"
                roll = f" · {int(r.switches)} switches" if groups is FUTURES else ""
                flags = r.degraded + r.unknown
                panels.append(
                    f'<article style="background:{color}"><b>{symbol}</b> {escape(label)}'
                    f'<strong>{r.bars:,} <small>bars</small></strong>'
                    f'<div>From {r.first}{roll}</div>'
                    f'<div>{r.weekend:,} weekend · {flags} flagged · {r.invalid} invalid</div></article>'
                )
            panels.append("</div></div>")
        panels.append("</section>")
    template = Path(__file__).with_name("coverage_map.template.html").read_text(encoding="utf-8")
    destination.write_text(template.replace("<!-- feeds -->", "".join(tabs + panels)), encoding="utf-8")
