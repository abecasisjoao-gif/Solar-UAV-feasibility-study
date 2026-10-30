"""Constroi data/risco_pontos.csv a partir da area ardida historica real do ICNF.

Fonte: Cartografia Nacional de Areas Ardidas do ICNF, servida no portal
ArcGIS REST publico do ICNF:

    https://sigservices.icnf.pt/server/rest/services/BDG/areas_ardidas/MapServer

Cada ano tem uma camada de poligonos de area ardida, com o campo AreaHaPoly,
a area SIG do poligono em hectares, e PI_Conc, o concelho de inicio. Este
script descarrega os poligonos dos anos 2011 a 2024 ja reprojetados para
WGS84 pelo proprio servidor (outSR=4326), calcula o centroide de cada
poligono, agrega os centroides numa grelha fina somando a area ardida como
peso, e escreve um CSV de colunas lat,lon,weight, o formato que o loader
pointfile de src/sim/coverage.py (_pointfile_risk) espera.

O resultado e um campo de risco de incendio real, nao ilustrativo: a
densidade espacial de area ardida ao longo de catorze anos. O ficheiro de
risco config/risco/portugal_icnf_areaardida.yaml aponta para o CSV com
risk_field.type: pointfile.

So depende de numpy e da biblioteca padrao, para nao precisar de geopandas
nem de pyproj: a reprojecao e feita no servidor e o centroide e calculado
aqui pela formula do centroide de poligono.

Uso, a partir da raiz do repositorio, com rede disponivel:

    python data/build_risco_pontos.py

Opcoes:
    --bin-deg 0.05      passo da grelha de agregacao, em graus (por omissao 0.05, ~5.5 km)
    --out data/risco_pontos.csv
    --min-area-ha 0.0   ignora poligonos abaixo desta area
    --keep-raw          guarda tambem data/_icnf_raw_centroids.csv, um ponto por incendio

Os ficheiros de dados em si nao sao versionados, ver data/README.md; este
script e o ficheiro de proveniencia gerado ao lado do CSV e que garantem a
reproducao.
"""
from __future__ import annotations

import argparse
import csv
import datetime as _dt
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

SERVICE = "https://sigservices.icnf.pt/server/rest/services/BDG/areas_ardidas/MapServer"

# id da camada ArcGIS -> ano civil. So os anos com camada anual e geometria
# acessivel; as camadas agregadas 1975_1989 / 1990_1999 / 2000_2008 ficam de
# fora, nao tem concelho e a de 1975_1989 nem sequer tem geometria servida.
LAYER_YEAR = {
    9: 2011, 8: 2012, 7: 2013, 6: 2014, 5: 2015, 4: 2016, 3: 2017,
    2: 2018, 1: 2019, 0: 2020, 15: 2021, 17: 2022, 18: 2023, 19: 2024,
}

# Caixa de Portugal continental, para descartar coordenadas fora do dominio
# (ilhas, ou geometria corrompida). O dominio do ficheiro de risco e mais
# apertado; esta caixa e so um filtro de sanidade largo.
LAT_MIN, LAT_MAX = 36.8, 42.3
LON_MIN, LON_MAX = -9.75, -6.0

PAGE = 1000
USER_AGENT = "uav-trajectory-feasibility-study/1.0 (academic; ICNF open data)"


def _get_json(url: str, tries: int = 4) -> dict:
    """GET com retry simples e mensagem clara em caso de falha persistente."""
    last = None
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=120) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:  # noqa: BLE001 - queremos reportar qualquer falha de rede
            last = exc
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"Falha a obter {url}: {last}")


def _layer_count(layer_id: int) -> int:
    q = urllib.parse.urlencode({"where": "1=1", "returnCountOnly": "true", "f": "json"})
    return int(_get_json(f"{SERVICE}/{layer_id}/query?{q}")["count"])


# Campos que queremos, se a camada os tiver. As camadas anuais de 2011 a 2013
# so tem OBJECTID/Ano/Shape/AreaHaPoly, sem concelho; pedir um campo que a
# camada nao tem faz o servidor devolver zero features sem erro, por isso
# construimos o outFields a partir da intersecao com os campos reais.
WANTED_FIELDS = ("AreaHaPoly", "Ano", "PI_Conc", "PI_Distrit")


def _layer_out_fields(layer_id: int) -> str:
    meta = _get_json(f"{SERVICE}/{layer_id}?f=json")
    have = {f["name"] for f in meta.get("fields", [])}
    fields = [f for f in WANTED_FIELDS if f in have]
    return ",".join(fields) if fields else "AreaHaPoly"


def _iter_features(layer_id: int):
    """Itera todas as features de uma camada, paginando por resultOffset.

    Geometria pedida ja em WGS84 (outSR=4326), com precisao de 5 casas
    decimais, cerca de um metro, mais do que suficiente para um centroide.
    """
    total = _layer_count(layer_id)
    out_fields = _layer_out_fields(layer_id)
    got = 0
    offset = 0
    while offset < total:
        q = urllib.parse.urlencode({
            "where": "1=1",
            "outFields": out_fields,
            "returnGeometry": "true",
            "outSR": "4326",
            "geometryPrecision": "5",
            "resultOffset": str(offset),
            "resultRecordCount": str(PAGE),
            "f": "json",
        })
        data = _get_json(f"{SERVICE}/{layer_id}/query?{q}")
        feats = data.get("features", [])
        if not feats:
            break
        for ft in feats:
            yield ft
        got += len(feats)
        offset += len(feats)
        print(f"  camada {layer_id}: {got}/{total}", end="\r", file=sys.stderr)
    print(f"  camada {layer_id}: {got}/{total}      ", file=sys.stderr)


def _ring_area_centroid(ring):
    """Area assinada e centroide de um anel (lista de [x, y]) pela formula do poligono.

    Devolve (area_assinada, cx, cy). Para um anel degenerado (area ~ 0)
    devolve a media dos vertices como centroide.
    """
    pts = np.asarray(ring, dtype=float)
    if len(pts) < 3:
        return 0.0, float(pts[:, 0].mean()), float(pts[:, 1].mean())
    x = pts[:, 0]
    y = pts[:, 1]
    x1 = np.roll(x, -1)
    y1 = np.roll(y, -1)
    cross = x * y1 - x1 * y
    area = 0.5 * float(cross.sum())
    if abs(area) < 1e-12:
        return 0.0, float(x.mean()), float(y.mean())
    cx = float(((x + x1) * cross).sum() / (6.0 * area))
    cy = float(((y + y1) * cross).sum() / (6.0 * area))
    return area, cx, cy


def _feature_centroid(geom):
    """Centroide (lon, lat) de uma geometria de poligono ESRI (chave 'rings').

    Usa o anel de maior area absoluta como representante; buracos e ilhas
    multipart menores nao deslocam de forma apreciavel um ponto que vai ser
    depois espalhado por um nucleo gaussiano de dezenas de km.
    """
    rings = geom.get("rings") if geom else None
    if not rings:
        return None
    best = None
    for ring in rings:
        area, cx, cy = _ring_area_centroid(ring)
        if best is None or abs(area) > abs(best[0]):
            best = (area, cx, cy)
    if best is None:
        return None
    return best[1], best[2]


def _raw_from_cache(cache_path: Path):
    """Le os centroides ja descarregados de um _icnf_raw_centroids.csv anterior."""
    raw = []
    with cache_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            raw.append((float(row["lat"]), float(row["lon"]), float(row["area_ha"]),
                        int(row["ano"]), (row.get("concelho") or "").strip()))
    return raw


def build(bin_deg: float, out_path: Path, min_area_ha: float, keep_raw: bool,
          from_raw: bool = False) -> dict:
    raw_points = []  # (lat, lon, weight_ha, ano, concelho)
    n_polys = 0
    n_skipped_geom = 0
    n_skipped_bbox = 0
    n_skipped_area = 0

    cache_path = out_path.parent / "_icnf_raw_centroids.csv"
    if from_raw:
        if not cache_path.exists():
            raise RuntimeError(f"--from-raw pedido mas {cache_path} nao existe; correr sem a opcao primeiro.")
        print(f"A reconstruir a partir de {cache_path} (sem rede).", file=sys.stderr)
        for lat, lon, area_ha, ano, conc in _raw_from_cache(cache_path):
            n_polys += 1
            if area_ha <= min_area_ha:
                n_skipped_area += 1
                continue
            raw_points.append((lat, lon, area_ha, ano, conc))
    else:
        for layer_id, year in sorted(LAYER_YEAR.items(), key=lambda kv: kv[1]):
            print(f"Ano {year} (camada {layer_id})", file=sys.stderr)
            for ft in _iter_features(layer_id):
                n_polys += 1
                attrs = ft.get("attributes", {})
                area_ha = attrs.get("AreaHaPoly")
                try:
                    area_ha = float(area_ha)
                except (TypeError, ValueError):
                    area_ha = 0.0
                if area_ha <= min_area_ha:
                    n_skipped_area += 1
                    continue
                cen = _feature_centroid(ft.get("geometry"))
                if cen is None:
                    n_skipped_geom += 1
                    continue
                lon, lat = cen
                if not (LAT_MIN <= lat <= LAT_MAX and LON_MIN <= lon <= LON_MAX):
                    n_skipped_bbox += 1
                    continue
                raw_points.append((lat, lon, area_ha, int(attrs.get("Ano") or year),
                                   (attrs.get("PI_Conc") or "").strip()))

    if not raw_points:
        raise RuntimeError("Nenhum poligono valido descarregado, abortar sem escrever CSV.")

    arr_lat = np.array([p[0] for p in raw_points])
    arr_lon = np.array([p[1] for p in raw_points])
    arr_w = np.array([p[2] for p in raw_points])

    # Agrega na grelha fina: soma a area ardida por celula, ponto no centro da celula.
    ilat = np.round(arr_lat / bin_deg).astype(np.int64)
    ilon = np.round(arr_lon / bin_deg).astype(np.int64)
    acc: dict[tuple[int, int], float] = {}
    for a, b, w in zip(ilat, ilon, arr_w):
        acc[(int(a), int(b))] = acc.get((int(a), int(b)), 0.0) + float(w)

    rows = sorted(
        ((k[0] * bin_deg, k[1] * bin_deg, v) for k, v in acc.items()),
        key=lambda r: (-r[2], r[0], r[1]),
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["lat", "lon", "weight"])
        for lat, lon, w in rows:
            writer.writerow([f"{lat:.4f}", f"{lon:.4f}", f"{w:.3f}"])

    if keep_raw:
        raw_path = out_path.parent / "_icnf_raw_centroids.csv"
        with raw_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["lat", "lon", "area_ha", "ano", "concelho"])
            for lat, lon, w, ano, conc in sorted(raw_points, key=lambda r: (r[3], -r[2])):
                writer.writerow([f"{lat:.5f}", f"{lon:.5f}", f"{w:.4f}", ano, conc])

    # Proveniencia por concelho, para o ficheiro de fonte. As camadas de
    # 2011 a 2013 nao trazem concelho, essa area entra em no_concelho_ha e
    # fica fora da tabela de topo, que so ordena concelhos identificados.
    by_conc: dict[str, float] = {}
    no_concelho_ha = 0.0
    for _, _, w, _, conc in raw_points:
        if conc:
            by_conc[conc] = by_conc.get(conc, 0.0) + w
        else:
            no_concelho_ha += w
    top_conc = sorted(by_conc.items(), key=lambda kv: -kv[1])[:15]

    stats = {
        "service": SERVICE,
        "years": f"{min(LAYER_YEAR.values())}-{max(LAYER_YEAR.values())}",
        "n_layers": len(LAYER_YEAR),
        "polygons_seen": n_polys,
        "polygons_used": len(raw_points),
        "skipped_no_geometry": n_skipped_geom,
        "skipped_outside_bbox": n_skipped_bbox,
        "skipped_below_min_area": n_skipped_area,
        "total_burned_ha": float(arr_w.sum()),
        "bin_deg": bin_deg,
        "grid_points": len(rows),
        "out_csv": str(out_path),
        "from_raw": from_raw,
        "retrieved_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "top_concelhos_by_burned_ha": top_conc,
        "no_concelho_ha": no_concelho_ha,
    }
    return stats


def _write_source_doc(stats: dict, out_path: Path) -> None:
    doc = out_path.parent / (out_path.stem + "_fonte.md")
    lines = [
        f"# Proveniencia de {out_path.name}",
        "",
        "Gerado por `data/build_risco_pontos.py`. **Nao editar a mao.**",
        "",
        "## Fonte",
        "",
        "Cartografia Nacional de Areas Ardidas, ICNF, portal ArcGIS REST publico:",
        "",
        f"    {stats['service']}",
        "",
        f"- Anos: {stats['years']} ({stats['n_layers']} camadas anuais)",
        "- Campo de area: `AreaHaPoly` (area SIG do poligono, hectares)",
        "- Reprojecao WGS84/EPSG:4326 feita pelo servidor (`outSR=4326`)",
        (f"- Reconstruido de cache local em: {stats['retrieved_utc']} (sem novo download)"
         if stats.get("from_raw") else f"- Descarregado em: {stats['retrieved_utc']}"),
        "",
        "> Qualquer utilizacao ou divulgacao desta informacao geografica obriga a",
        "> indicar a origem e autoria: ICNF.",
        "",
        "## Processamento",
        "",
        f"- Poligonos lidos: {stats['polygons_seen']}",
        f"- Poligonos usados: {stats['polygons_used']} "
        f"(descartados: {stats['skipped_no_geometry']} sem geometria, "
        f"{stats['skipped_outside_bbox']} fora da caixa de Portugal continental, "
        f"{stats['skipped_below_min_area']} abaixo da area minima)",
        f"- Area ardida total somada: {stats['total_burned_ha']:,.0f} ha",
        f"- Centroide de cada poligono pela formula do centroide de poligono, "
        f"anel de maior area como representante",
        f"- Agregacao numa grelha de {stats['bin_deg']} graus "
        f"(~{stats['bin_deg'] * 111.0:.1f} km), soma da area ardida por celula",
        f"- Pontos na grelha final: {stats['grid_points']}",
        "",
        "## Concelhos com mais area ardida no periodo (info)",
        "",
        f"As camadas anuais de 2011 a 2013 nao trazem concelho; {stats['no_concelho_ha']:,.0f} ha "
        "(cerca de {:.0f}%) da area ardida do periodo nao esta atribuida a concelho e nao aparece "
        "na tabela abaixo. Nao afeta o campo espacial, so esta tabela de proveniencia.".format(
            100.0 * stats["no_concelho_ha"] / max(stats["total_burned_ha"], 1.0)
        ),
        "",
        "| Concelho | Area ardida acumulada [ha] |",
        "|---|---|",
    ]
    for conc, ha in stats["top_concelhos_by_burned_ha"]:
        lines.append(f"| {conc} | {ha:,.0f} |")
    lines.append("")
    doc.write_text("\n".join(lines), encoding="utf-8")
    print(f"Proveniencia escrita em {doc}", file=sys.stderr)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bin-deg", type=float, default=0.05, help="passo da grelha de agregacao em graus")
    parser.add_argument("--out", type=Path, default=Path("data/risco_pontos.csv"))
    parser.add_argument("--min-area-ha", type=float, default=0.0, help="ignora poligonos abaixo desta area")
    parser.add_argument("--keep-raw", action="store_true", help="guarda tambem um ponto por incendio")
    parser.add_argument("--from-raw", action="store_true",
                        help="reconstroi de data/_icnf_raw_centroids.csv sem rede, para reafinar --bin-deg")
    args = parser.parse_args(argv)

    stats = build(args.bin_deg, args.out, args.min_area_ha, args.keep_raw or args.from_raw, args.from_raw)
    _write_source_doc(stats, args.out)

    print(f"\nEscrito {args.out}: {stats['grid_points']} pontos de grelha, "
          f"{stats['total_burned_ha']:,.0f} ha de area ardida, anos {stats['years']}.")


if __name__ == "__main__":
    main()
