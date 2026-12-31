"""Interactive web map of the results (task J6, Juliet).

One self-contained HTML file: satellite basemap, the nine lake outlines coloured by
direction of change (blue expanding, orange shrinking, grey stable), and a pop-up for each
lake with its 2010 and 2025 areas, trend, confidence and a small chart of its yearly area.

Output: app/index.html   (open it in any browser; no server needed)
To put it online for free: in the repo's GitHub settings -> Pages, choose "Deploy from a
branch", branch main, folder /docs, and copy app/index.html to docs/map.html. Optional.

Run after src.analysis.rank:
    python -m src.analysis.web_map
"""
from __future__ import annotations

import base64
import io

import folium
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src.common import PROCESSED, REPO, RESULTS, load_lakes  # noqa: E402

COLORS = {"expanding": "#257de0", "shrinking": "#f47230", "stable": "#9c9c9c"}
OUT = REPO / "app" / "index.html"


def sparkline(g: pd.DataFrame, color: str) -> str:
    """Small PNG chart of a lake's reliable yearly areas, as a base64 data URI."""
    g = g[g.reliable.astype(str).str.lower() == "true"].sort_values("year")
    fig, ax = plt.subplots(figsize=(3.2, 1.4), dpi=110)
    ax.plot(g.year, g.area_km2, color=color, lw=1.8)
    ax.plot(g.year, g.area_km2, "o", color=color, ms=2.5)
    ax.set_xlim(1983, 2026)
    ax.tick_params(labelsize=6, colors="#666666")
    ax.set_ylabel("km²", fontsize=6, color="#666666")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    fig.tight_layout(pad=0.3)
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def fmt(v, unit="", digits=1, sign=False):
    if pd.isna(v):
        return "n/a"
    return f"{v:{'+' if sign else ''}.{digits}f}{unit}"


def build(lakes, ranking: pd.DataFrame, wofs: pd.DataFrame, out=OUT):
    m = folium.Map(location=[0.6, 36.4], zoom_start=6, tiles=None, control_scale=True)
    # Satellite is the default. Streets uses Esri, not tile.openstreetmap.org: OSM's servers
    # block requests with no Referer header, which is what a browser sends for a file:// page.
    folium.TileLayer("Esri.WorldImagery", name="Satellite").add_to(m)
    folium.TileLayer("Esri.WorldTopoMap", name="Streets", show=False).add_to(m)
    rk = ranking.set_index("lake_id")
    for _, lake in lakes.iterrows():
        r = rk.loc[lake.lake_id] if lake.lake_id in rk.index else None
        d = r["direction"] if r is not None else "stable"
        color = COLORS.get(d, "#9c9c9c")
        chart = sparkline(wofs[wofs.lake_id == lake.lake_id], color)
        html = f"""<div style="font-family:Arial,sans-serif;font-size:12px;width:260px">
          <b style="font-size:14px">{lake['name']}</b><br>
          <span style="color:#666">{lake.type} lake · rank {int(r['rank']) if r is not None else '-'} of {len(rk)}</span>
          <table style="margin-top:6px;font-size:12px">
            <tr><td>Area 2010</td><td><b>{fmt(r["area_2010_km2"] if r is not None else None, ' km²')}</b></td></tr>
            <tr><td>Area 2025</td><td><b>{fmt(r["area_2025_km2"] if r is not None else None, ' km²')}</b></td></tr>
            <tr><td>Change</td><td><b>{fmt(r["pct_change"] if r is not None else None, '%', sign=True)}</b></td></tr>
            <tr><td>Trend 2010–25</td><td>{fmt(r["trend_pct_per_yr"] if r is not None else None, '% per year', 2, True)}
                (p = {fmt(r["trend_p_value"] if r is not None else None, '', 3)})</td></tr>
            <tr><td>Direction</td><td><b style="color:{color}">{d}</b></td></tr>
            <tr><td>Confidence</td><td>{r["confidence"] if r is not None else 'n/a'}</td></tr>
          </table>
          <img src="{chart}" style="width:250px;margin-top:4px"><br>
          <span style="color:#666;font-size:10px">Yearly open-water area, WOfS, reliable years only</span></div>"""
        geom = lake.geometry.simplify(0.002, preserve_topology=True)
        folium.GeoJson(
            geom.__geo_interface__,
            style_function=lambda _, c=color: {"color": c, "weight": 2.5, "fillColor": c, "fillOpacity": 0.25},
            highlight_function=lambda _: {"weight": 4, "fillOpacity": 0.45},
            tooltip=f"{lake['name']}: {d}",
            popup=folium.Popup(html, max_width=290),
            name=lake["name"],                     # label in the layer menu
        ).add_to(m)
    legend = "".join(f'<div><span style="display:inline-block;width:12px;height:12px;background:{c};'
                     f'margin-right:6px;opacity:.8"></span>{k.capitalize()}</div>' for k, c in COLORS.items())
    m.get_root().html.add_child(folium.Element(
        f'<div style="position:fixed;bottom:24px;left:24px;z-index:9999;background:white;padding:10px 12px;'
        f'border-radius:6px;font:12px Arial;box-shadow:0 1px 4px rgba(0,0,0,.3)">'
        f'<b>Kenyan Lakes Change Monitor</b><br><span style="color:#666">Change in open-water area, 2010–2025'
        f'</span>{legend}<div style="color:#666;margin-top:4px">Click a lake for details</div></div>'))
    folium.LayerControl().add_to(m)
    out.parent.mkdir(parents=True, exist_ok=True)
    m.save(str(out))
    print(f"-> {out}")


def main():
    build(load_lakes(), pd.read_csv(RESULTS / "vulnerability_ranking.csv"), pd.read_csv(PROCESSED / "wofs_areas.csv"))


if __name__ == "__main__":
    main()
