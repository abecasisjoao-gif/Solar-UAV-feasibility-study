# Dados externos

Pasta para mapas de risco e outros dados geográficos que não são gerados
pelo código.

## Ficheiro de pontos de risco, `pointfile`

O Bloco C, `src/sim/coverage.py`, lê um campo de risco de incêndio. O tipo
`parametric` (`config/risco/portugal_parametrico.yaml`) é ilustrativo. O tipo
`pointfile` (`config/risco/portugal_icnf_areaardida.yaml`) usa dados reais a
partir de um CSV de colunas `lat,lon,weight`.

## Gerar o CSV de dados reais: `build_risco_pontos.py`

`python data/build_risco_pontos.py` (a partir da raiz do repositório, com
rede) descarrega a Cartografia Nacional de Áreas Ardidas do ICNF do
portal ArcGIS REST público
(`https://sigservices.icnf.pt/server/rest/services/BDG/areas_ardidas/MapServer`),
uma camada de polígonos de área ardida por ano, 2011 a 2024. Para cada
polígono calcula o centróide (a reprojeção para WGS84 é feita pelo servidor,
`outSR=4326`, por isso não é preciso `pyproj` nem `geopandas`) e agrega os
centróides numa grelha de `--bin-deg` graus (0.05 por omissão, ~5.6 km),
somando `AreaHaPoly` como peso. Escreve `data/risco_pontos.csv` e um
`data/risco_pontos_fonte.md` com a proveniência (serviço, anos, contagem de
polígonos, área total, data de descarga, concelhos com mais área ardida).

- `--keep-raw` guarda também `data/_icnf_raw_centroids.csv`, um ponto por
  incêndio, usado por `--from-raw` para reafinar a grelha sem voltar a
  descarregar.
- `--from-raw --bin-deg 0.05` reconstrói o CSV a partir do cache local.

Nenhum dos ficheiros gerados é versionado (ver `.gitignore`). A reprodução
depende do script, do YAML de risco e do `_fonte.md` gerado.

## Formato do `pointfile` (qualquer outra fonte)

Para usar outro mapa, colocar aqui um CSV e apontar `pointfile_path` para
ele num ficheiro `config/risco/*.yaml` com `risk_field.type: pointfile`.

Formato: uma linha de cabeçalho, depois uma linha por ponto.

```csv
lat,lon,weight
40.20,-7.75,1.0
41.55,-7.25,0.85
```

- `lat`, `lon` em graus decimais, WGS84 / EPSG:4326.
- `weight` é o peso de risco relativo do ponto, adimensional; a escala não
  importa, o campo é normalizado a [0, 1] depois de somar todos os núcleos.

Cada ponto é espalhado por um núcleo gaussiano de `pointfile_sigma_km`
(campo do ficheiro de risco). Para polígonos, como as Áreas Integradas de
Gestão da Paisagem da DGT, exportar os centróides das parcelas, um ponto por
polígono, com `weight` proporcional à área ou à prioridade.

Fontes possíveis: serviços WMS/WFS da DGT, cartografia de risco de incêndio
do ICNF.

Os ficheiros de dados em si não são versionados; ficam versionados este
README e o script `build_risco_pontos.py`.
