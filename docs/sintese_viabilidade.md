# Síntese de viabilidade, UAV solar de vigilância de incêndios

Documento de topo do estudo. Junta os quatro blocos da coluna de simulação numa
conclusão e pode ser lido sozinho: diz o que o estudo conclui, com que números
e sob que pressupostos. Os detalhes de formulação estão no `README.md` e em
`docs/formulacao_excursao.md`.

## A frase de topo, instanciada

> N drones em M zonas garantem resposta em menos de T minutos, dado um raio de
> excursão r.

Para o alvo de resposta de **20 minutos**, cenário ilustrativo `excursao_base`
(verão, Serra da Estrela), campo de risco de área ardida histórica real do
ICNF, 2011-2024:

| Grandeza | AtlantikSolar (referência) | LEEUAV (secundária) |
|---|---|---|
| **r**, raio de excursão, do orçamento `T(r) ≤ 20 min` | **19,3 km** | 20,3 km |
| **T(r)** ao raio derivado | 20,0 min | 20,0 min |
| **M**, zonas, cobertura gulosa ponderada por risco (95 % do risco) | **18** | 19 |
| **N**, drones, `M × (estação + reserva)` | **54** (2 + 1 por zona) | 38 (1 + 1 por zona) |
| Risco de incêndio coberto | 95,2 % | 95,2 % |
| Capacidade de excursões noturnas **por drone** ao raio r | 1 | **0** |
| Operação noturna ao raio r | viável, 2 drones/zona por partilha de carga | **inviável a qualquer N** |

Com o campo de risco paramétrico ilustrativo (focos gaussianos), o
AtlantikSolar dá **M = 32** e **N = 96**. A área ardida real está muito mais
concentrada no Pinhal Interior, na Serra da Estrela e nas Beiras do que os focos
largos do campo ilustrativo, por isso bastam menos zonas para cobrir 95 % do
risco.

Para o AtlantikSolar a frase de topo fecha: 54 drones em 18 zonas cobrem 95 % do
risco de incêndio histórico de Portugal continental com resposta em menos de 20
minutos, com um raio de excursão de 19 km e operação noturna dimensionada para 2
excursões por zona. Para o LEEUAV a cobertura geográfica e o tempo de resposta
fecham com números semelhantes, mas a plataforma **não faz voo solar persistente
de 24 h**: a bateria de 93 W·h não atravessa a noite (confirmado pela Fase 2 e
pela Fase 0). Mais drones não resolvem a operação noturna, porque nenhum número
compensa uma célula que não sobrevive à noite.

## Como se chega a cada número, o pipeline

1. **Bloco A, energia e alcance.** Fases 0 a 3 da escada de fidelidade.
   - Fase 0 valida o modelo solar de céu limpo em grandezas inequívocas: pico de
     irradiância **853,7 W/m²** e irradiação diária **6,16 kWh/m²**, ambos
     coincidentes com uma verificação independente.
   - Fase 1, excursão de 20 km: o AtlantikSolar gasta **28 W·h** (3,9 % da
     bateria), o LEEUAV **62,6 W·h** (67 %). A re-subida após a observação é o
     custo dominante.
   - Fase 2, loiter solar 24 h com painel horizontal: o AtlantikSolar faz voo
     persistente confortável (bateria mínima ~510 W·h contra reserva de 144, em céu
     limpo e real). O limite é a bateria, e a saturação desperdiça 600 a 1400
     W·h/dia. O LEEUAV é **fisicamente inviável** para 24 h, com défice real.
   - Fase 3, pranchamento assimétrico para o sol: **ganho indistinguível de
     zero**. Num loiter em volta coordenada, o arrasto induzido de pranchar
     cancela o ganho solar de reorientar o painel.
2. **Bloco B, guiamento em laço fechado** (`src/sim/guidance_policy.py`). Uma lei
   de realimentação que decide a velocidade de loiter em função da margem de
   energia `m = E − E_req`, com `E_req` a energia mínima para sobreviver à janela
   voando à velocidade de potência mínima. **Nunca escolhe velocidade acima de
   `v_loiter`**, porque não pode converter o excedente das horas de saturação em
   velocidade extra, e trata a energia da bateria como restrição, nunca como
   objetivo. No caso nominal iguala o plano offline (resultado nulo). Só numa
   janela estreita de erro de previsão severo (`kc` 1,0 → 0,21) preserva a
   persistência que o plano de velocidade fixa perde, abrandando para `v_mp` em
   ~12 % das horas de sol. A velocidade tem pouca autoridade energética num
   airframe eficiente.
3. **Bloco C, cobertura nacional** (`src/sim/coverage.py`). O raio `r` deriva da
   inversão do `T(r)` do Bloco D para o alvo de resposta. Uma cobertura gulosa
   de discos de raio `r`, ponderada por risco × área de célula, coloca zonas até
   cobrir 95 % do risco: `M` é o número de zonas. A estação de cada zona é
   dimensionada por **partilha de carga noturna** (capacidade de excursões
   noturnas por drone × drones em estação ≥ excursões noturnas esperadas por
   zona), e `N = M × (estação + reserva)`.
4. **Bloco D, tempo de resposta** (`src/sim/response_time.py`).
   `T(r) = t_comando + t_transito(r)`. `t_comando` é a latência de rádio
   (ESTIMATIVA, 30 s). `t_transito` é o tempo de voo do loiter até à vertical do
   alvo, com ida em dash nivelado, calculado por integração para a frente. Ao raio
   ilustrativo de 10 km e dash nominal, o AtlantikSolar responde em **10,6 min**
   (dash saturado em potência a 16,2 m/s efetivos) e o LEEUAV em 10,1 min. `T`
   cresce de forma quase linear com `r`.

## Pressupostos aceites

Todos os valores abaixo, e os restantes marcados `ESTIMATIVA`, `ASSUNCAO` ou `PROVISORIO` nos YAML, são pressupostos aceites do estudo. As conclusões dependem destes valores.

Nenhum campo de que uma fase dependa está por preencher (`require_value` falha
alto). Os valores assumidos que mais mexem no resultado, com o efeito de estarem
errados (tabela completa no `README.md`, secção "Limitações e
pressupostos aceites"):

| Campo | Valor | Onde entra | Efeito se errado |
|---|---|---|---|
| `propulsion.power_max` (AtlantikSolar) | 150 W | teto de potência, dash do Bloco D | limita a velocidade de dash útil e o `T` mínimo |
| `solar.temperature_derate` / `conversion` (AtlantikSolar) | 0,90 / 0,93 | cadeia de recolha solar | escala ~linear a energia solar → margem de persistência → `N` |
| `system.constant_load_power` | 5,0 W | carga de sistema (Fases 0/2, persistência) | desloca a margem de persistência e a capacidade de excursões noturnas → `N` |
| `mass.max_takeoff_mass` | 7,5 / 6,49 kg | restrição estrutural no dimensionamento de bateria | desloca o ótimo de bateria |
| `response.command_latency_s` | 30 s | termo fixo de `T(r)` | soma constante a `T`; ~2,5 % do alvo de 20 min |
| `response.dash_speed_fraction` | 0,9 | ponto nominal de dash | escolhe o ponto na curva `T`-vs-velocidade (varrida por inteiro) |

O campo de risco real do ICNF são dados e não um pressuposto. O parâmetro de
alisamento `pointfile_sigma_km = 15 km` é uma escolha (M varia de 15 a 26 para
sigma de 10 a 25 km).

## Validação e limites do modelo

O modelo dá sempre um número, e a validação serve para distinguir o que é físico
do que é artefacto. Três verificações condicionam a leitura dos resultados:

1. **Validação em grandezas inequívocas.** O modelo solar valida-se contra
   grandezas de definição inequívoca (pico de irradiância, irradiação diária) e
   evita grandezas difíceis de replicar, como a autonomia máxima limitada por
   armazenamento. A diferença de energia entre agosto e março
   reflete a diferença de velocidade de cruzeiro entre os cenários, não um erro
   do modelo solar.
2. **Ganho do pranchamento assimétrico (Fase 3).** O ganho medido numa malha
   grosseira (+1,28 %) não sobrevive ao refinamento de malha: muda de sinal e
   deixa de convergir, porque resulta da diferença entre dois números grandes com
   erros de discretização diferentes. O resultado final é **nulo**,
   indistinguível de zero em ambas as posições do sol.
3. **Dimensionamento de bateria.** Sem restrição de massa máxima de descolagem
   o ótimo seria de 4700 W·h, fisicamente impossível (18,7 kg de bateria num
   avião de 6,9 kg). Com ela, o ótimo cai para ~812 W·h, perto da bateria real de
   720 W·h.

Um resultado nulo ou negativo reporta-se como tal.

## Limitações e pressupostos aceites

Limitações declaradas do estudo:

- **A ferramenta é o Dymos** (sobre OpenMDAO), e a coluna toda assenta nessa
  escolha. A observação está modelada só até ao alvo: a manobra de confirmação do
  foco não entra no tempo de resposta.
- **O mapa de risco** usa a área ardida histórica real do ICNF (2011-2024).
  Outros campos, como a carta de perigosidade de incêndio rural do ICNF ou as
  AIGP da DGT, não foram cruzados.
- **A latência de rádio** (`response.command_latency_s`) é uma ESTIMATIVA de
  30 s, sem modelo de datalink nem termo dependente do alcance (ligação direta
  vs retransmissão).
- **A política de guiamento em laço fechado** está implementada e testada, mas o
  seu valor real, a inibição de excursões discricionárias sob stress de energia,
  não é quantificado por este balanço de loiter puro.
- **Os campos ESTIMATIVA da tabela acima**, sobretudo `power_max`, a cadeia solar
  do AtlantikSolar e a carga de sistema, são pressupostos aceites sem
  validação de bancada.

## Conclusão

Para o **AtlantikSolar**, plataforma de referência, o estudo fecha: uma frota da ordem de **50 a 100 drones** (54 com o mapa de
risco real, 96 com o campo ilustrativo mais espalhado), em **18 a 32 zonas** de
loiter, cobre 95 % do risco de incêndio histórico de Portugal continental com
**resposta abaixo de 20 minutos** e um raio de excursão de ~19 km, com operação
noturna dimensionável. O número exato de `N` depende sobretudo do mapa de risco
adotado e de alguns pressupostos de energia (cadeia solar, carga de sistema).

Para o **LEEUAV**, a cobertura geográfica e o tempo de resposta são
comparáveis, mas a plataforma **não é viável para voo persistente de 24 h**: a
operação noturna falha por falta de energia da célula, e não por dimensionamento da frota.

A conclusão depende dos pressupostos listados e do âmbito da observação tal como
modelado.
