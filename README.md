# uav-trajectory

Motor de otimização de trajetória para um UAV solar de voo persistente, dedicado à vigilância de incêndios. É a coluna de simulação e GNC de um estudo de viabilidade. Está construído em Dymos sobre o OpenMDAO e é agnóstico à aeronave. Todos os parâmetros de aeronave e de cenário entram por ficheiro YAML, e nenhum valor está cravado no código. A plataforma, o cenário e a fase escolhem-se em runtime por linha de comando.

A conclusão de topo do estudo está em [`docs/sintese_viabilidade.md`](docs/sintese_viabilidade.md). Tem a forma "N drones em M zonas garantem resposta em menos de T minutos, dado um raio de excursão r", instanciada com números para as duas plataformas. Este README documenta a arquitetura, cada fase e ferramenta, e as notas de formulação.

## Escada de fidelidade

- Fase zero: valida o modelo solar antes de confiar nele. Usa painel horizontal e não tem excursão. Compara com grandezas de referência inequívocas (pico de irradiância, irradiação diária e potência de cruzeiro) na condição de referência da Parada. Não compara com a autonomia máxima limitada por armazenamento, cuja definição é difícil de replicar ao certo (ver a nota abaixo). Implementada.
- Fase um: excursão em plano vertical a partir de um loiter de vigilância. Implementada a fundo.
- Fase dois: loiter com balanço solar e painel horizontal. Implementada, converge em modo de saída 0, mas só depois de a Fase zero validar a autonomia do LEEUAV. A formulação, incluindo a justificação da altura de loiter fixa, está na nota sobre voo nivelado e objetivo sem saturação, mais abaixo.
- Fase três: loiter tridimensional com pranchamento assimétrico para o sol, a otimização central do estudo. Implementada, converge com IPOPT tanto com o ficheiro sintético como com o AtlantikSolar real. A órbita tem forma livre e fica confinada a uma zona de vigilância. A formulação isola o ganho do pranchamento de qualquer efeito de eficiência de velocidade e liberta a forma da órbita, para o pranchamento se poder moldar ao sol. Está descrita na nota sobre a duração fixa da volta e a referência de comparação e na nota da órbita de forma livre, abaixo.

A formulação matemática completa da Fase um está descrita em [`docs/formulacao_excursao.md`](docs/formulacao_excursao.md).

Além da escada de fidelidade, o motor inclui duas ferramentas complementares que reutilizam a física existente em vez de a duplicar. Uma é uma simulação da excursão por integração para a frente, distinta da otimização por colocação da Fase um, com um visualizador dedicado. A outra é um modelo de bateria acoplado à massa, usado num estudo de dimensionamento. Ver [Simulação da excursão por integração para a frente](#simulação-da-excursão-em-plano-vertical-por-integração-para-a-frente) e [Bateria acoplada à massa e estudo de dimensionamento](#bateria-acoplada-à-massa-e-estudo-de-dimensionamento) abaixo.

### Modelo solar e ceu limpo contra ceu real

O modelo solar, em `src/physics/solar.py`, segue o modelo de céu limpo r.sun reimplementado pela Parada no capítulo 5 da tese, 2016. Calcula a posição solar, a declinação e a altitude, a irradiância extraterrestre, o feixe direto e a componente difusa, tudo em função da data, da hora solar local e da localização do cenário. Um índice de céu limpo climatológico, `kc`, entra como derating médio constante. Por omissão vale `1`, ou seja, céu limpo.

O céu limpo sobrestima sistematicamente a energia disponível face ao céu real. A Fase zero usa por isso sempre céu limpo, com `kc` igual a um, porque assim é reprodutível e comparável aos valores de referência. A Fase dois corre duas vezes. Uma corrida é em céu limpo e dá o limite otimista. A outra usa um `kc` real climatológico ilustrativo e dá o número defensável. O `resumo.json` dessa fase reporta as duas energias finais lado a lado.

A normal do painel entra no modelo solar como uma entrada vetorial, por omissão vertical (painel horizontal), que é o caso das Fases zero e dois. O vetor do sol tem as três componentes (leste, norte e cima) e obtém-se da elevação e do azimute solar com `sun_vector_earth_frame`, em `src/physics/solar.py`. Na Fase três, `PanelNormalComp` inclina essa normal com o ângulo de pranchamento e o rumo da aeronave, através de `panel_normal_vector`, sem reescrever o resto do modelo de irradiância. Para pranchamento nulo a normal reduz-se exatamente ao caso vertical das Fases zero e dois, o que está verificado em `tests/test_solar.py`. A componente difusa usa o fator de vista de céu isotrópico: a difusa inclinada é igual à difusa horizontal vezes (1 + cosseno do ângulo de inclinação) a dividir por dois, em `clear_sky_diffuse_tilted`.

### Limite de capacidade da bateria

O `LoiterODE`, em `src/ode/loiter_ode.py`, limita a carga da bateria à sua capacidade, dada pelo campo `battery.capacity_energy` do YAML de aeronave. O módulo de fase que monta o ODE converte esse valor de watt-hora para joule. A descarga nunca é limitada. A carga é travada de forma suave à medida que a energia se aproxima da capacidade, por um fator de aceitação de carga entre um e zero, um smoothstep cúbico contínuo e de derivada contínua. Assim não se partem as derivadas usadas pelo otimizador nas Fases dois e três.

Sem este limite a bateria carregaria acima da carga cheia ao meio-dia e bancaria todo o excedente solar do dia. Isso é fisicamente impossível e inflaria a autonomia simulada da Fase zero: cerca de 14.5 horas sem limite, contra cerca de 11.7 com ele, no equinócio de março. A tese da Parada modela este limite de forma explícita, porque as baterias não conseguem reter toda a energia solar.

### Voo nivelado exato e objetivo sem saturação, a formulação da Fase dois

A formulação da Fase dois assenta em três escolhas de desenho: voo nivelado por construção, um objetivo sem saturação e uma altura de loiter fixa.

Voo nivelado por construção. Em voo nivelado o `CL` fica determinado pela velocidade: `CL` é igual a duas vezes o peso a dividir por rho vezes `v` ao quadrado vezes a área alar. Tratar `v` e `CL` como controlos independentes, ligados por uma restrição de `load_factor` numa faixa estreita em torno de um, daria dois controlos amarrados por uma quase-igualdade em cada nó. A matriz de restrições ficaria quase singular e o SLSQP não a resolve. Em `src/ode/loiter_ode.py`, o `LoiterODE` assume por isso voo nivelado por construção. O `LevelFlightCLComp` calcula internamente o `CL` de equilíbrio a partir de `v`, a sustentação iguala o peso exatamente, e não é preciso restrição de fator de carga. A Fase dois tem `v` como único controlo de voo. O envelope de `CL` impõe-se como restrição de trajeto sobre o `CL` calculado, entre `cl_min` e `cl_max`, para o voo ficar na zona admissível, longe da perda.

Objetivo sem saturação. A energia da bateria está limitada pela capacidade, como se viu na secção acima. Maximizar a energia final em céu limpo daria um objetivo preso no teto, plano, com gradiente quase nulo e sem direção de descida para o otimizador. Em `src/phases/phase2_loiter_solar.py` a Fase dois tem por isso dois estados de energia. O estado `E` é a energia real da bateria, com o teto de capacidade, e serve apenas para a restrição de reserva mínima. O estado `E_margin` é a margem de energia líquida acumulada, com taxa `P_net` e sem qualquer limitação de carga. O objetivo é maximizar o valor final de `E_margin`, que é suave e não satura. O `resumo.json` da Fase dois reporta as duas grandezas, a margem bruta otimizada e a energia real da bateria. A diferença entre as duas mostra quanta energia solar se perde por a bateria pequena não a conseguir guardar.

Altura de loiter fixa. Com o painel horizontal, a potência solar disponível e a potência necessária ao voo aumentam ambas suavemente com a altitude. A primeira cresce porque há menos atmosfera a atravessar, a segunda porque o ar é menos denso. Esse compromisso favorece sempre subir dentro do envelope, pelo que a altura ótima, quando é variável de otimização, é sempre o teto do envelope. É uma solução encostada a um limite, que não traz informação nova e que, combinada com um objetivo quase plano perto da potência mínima, impede o SLSQP de convergir. A altura de loiter é por isso um parâmetro de cenário fixo, `opt=False`, lido de `loiter.altitude_h_loiter`, tal como na Fase zero. É uma escolha operacional, perto da zona de vigilância e dentro do espaço aéreo permitido, e não uma grandeza a maximizar contra o envelope. O único grau de liberdade é o perfil de velocidade ao longo do dia. É um sub-problema bem posto que converge depressa, em poucas dezenas de iterações, com modo de saída 0. Para estudar o compromisso entre altitude e energia, corre-se a Fase dois várias vezes, cada uma com um cenário de altura de loiter fixa diferente, e compara-se a margem de energia diária entre as corridas. É uma varredura externa ao otimizador e não está implementada (ver a nota de cabeçalho de `src/phases/phase2_loiter_solar.py`).

Nota sobre a aeronave usada para validar a convergência. A bateria do LEEUAV, de cerca de 93 W·h, é pequena de mais para sustentar voo noturno contínuo. A Fase zero já confirma uma autonomia de apenas 7.5 a 10 horas para essa aeronave, ou seja, não é voo persistente. A restrição de reserva mínima da Fase dois é por isso genuinamente inviável para o LEEUAV num loiter de vinte e quatro horas, por uma margem larga e qualquer que seja a formulação. Nenhuma reformulação resolve uma inviabilidade física real. O teste de convergência de `tests/test_phase2.py` usa então o AtlantikSolar, com bateria de 720 W·h, a plataforma em que o loiter solar de vinte e quatro horas tem resposta viável. O teste confirma modo de saída 0 tanto em céu limpo como em céu real.

### Fase três, pranchamento assimétrico para o sol, uma volta a duração fixa

A Fase três estende a Fase dois com um `Loiter3DODE` distinto, em `src/ode/loiter_ode_3d.py`. Este acrescenta a cinemática horizontal (posição `x`, `y` e rumo `psi`) e o ângulo de pranchamento `phi` como controlo. Numa volta coordenada o fator de carga é `n = 1 / cos(phi)`. O `BankedFlightCLComp` generaliza por isso o `LevelFlightCLComp` da Fase dois, multiplicando o `CL` de equilíbrio de voo nivelado por esse `n`. O arrasto induzido, dentro de `CD = CD0 + k CL²`, sobe automaticamente com o quadrado do fator de carga, e esse é o custo de propulsão do pranchamento. O `PanelNormalComp` inclina a normal do painel com `phi` e `psi`, e o `SolarPowerComp`, sem alterações, recebe essa normal em vez do valor por omissão vertical.

Ao contrário da Fase dois, que otimiza vinte e quatro horas inteiras, a Fase três otimiza uma única volta de loiter fechada, a uma posição do sol fixa. O instante do dia representativo é escolhido pelo chamador, em `t_solar_hours`. Uma volta demora de segundos a poucos minutos, muito menos do que o necessário para a posição do sol mudar de forma apreciável. Otimizar o dia inteiro, com o perfil de pranchamento a variar também com a posição do sol, está fora do âmbito do estudo (ver Limitações e pressupostos aceites).

A duração da volta é fixa e não uma variável de projeto livre. Com a duração livre, o otimizador teria um atalho sem relação com o pranchamento assimétrico: alongar a volta inteira, bancando ainda menos do que o mínimo de referência, aumenta sempre a energia líquida acumulada numa volta mais longa e mais lenta. Em `src/phases/phase3_loiter_3d.py`, a duração fixa-se ao período nominal de uma volta ao raio e à velocidade de loiter do cenário, `2 pi R / v_loiter`. O `R` vem de um campo de cenário dedicado, `loiter.radius_r_loiter`, distinto de `excursion.radius_r` da Fase um. Isto traduz literalmente a ideia de que o custo de virar já está parcialmente pago, porque o drone tem de pranchar para fazer as voltas de vigilância. O único grau de liberdade genuíno que resta ao otimizador é a forma do perfil de `phi` e `v` ao longo da volta, e a duração deixa de contar.

A referência de comparação está amarrada à mesma duração fixa e não a um raio livre. O ganho do pranchamento mede-se contra uma volta de referência com `phi` e `v` constantes. O pranchamento é o mínimo necessário para fechar a órbita nessa mesma duração, `tan(phi) = 2 pi v / (g T)`, e a volta calcula-se diretamente por integração trapezoidal em `reference_loiter_result`, sem otimização de trajetória. A velocidade de referência não fica presa a `loiter.speed_v_loiter`. Escolhe-se por uma busca escalar dentro do envelope de velocidade, a que maximiza a energia líquida dessa volta de pranchamento constante.

Esta amarração é essencial. Uma referência com raio de loiter fixo, em vez de duração fixa, obedeceria a uma relação `phi`-`v` diferente da órbita otimizada, que só fecha em duração e não em raio. Essa assimetria deixaria a órbita otimizada explorar uma combinação `phi`-`v` mais económica só por causa dessa liberdade extra, e não por pranchamento assimétrico para o sol. O "ganho" reportado sairia quase idêntico a sol baixo e a sol alto. Ao amarrar as duas voltas à mesma relação duração-fixa entre `phi` e `v`, o ganho reportado fica isolado à forma do perfil de pranchamento, que é o único grau de liberdade que interessa medir. O raio de referência é realisticamente apertado, `100 m` nos cenários ilustrativos, e o pranchamento de referência fica em poucos graus, com folga suficiente acima e abaixo para o perfil ótimo se poder moldar. Um raio muito maior, como o de `excursion.radius_r`, deixaria o pranchamento de referência demasiado próximo de zero para haver margem de manobra.

O objetivo mantém-se um único estado de energia `E`, sem o teto de bateria a interferir. Com o horizonte de uma única volta, a variação de energia é pequena face à capacidade da bateria. Por isso `E` arranca a meio da capacidade, longe da reserva mínima e do teto de carga suave, e nenhum dos dois limites influencia a medição do ganho. O objetivo é maximizar o valor final de `E`, o que equivale a maximizar a energia líquida recolhida na volta, já que a energia inicial é fixa.

### Fase três: órbita de forma livre dentro de uma zona de vigilância

A forma da órbita é livre para o pranchamento se poder moldar ao sol. Se o ponto de partida estivesse fixo na origem e a estimativa inicial e a referência fossem ambas a mesma volta circular simétrica, o otimizador ficaria preso perto dessa solução trivial. Esconderia assim o benefício do pranchamento, caso existisse. A formulação abaixo liberta a forma da órbita.

Órbita de forma livre dentro de uma zona de vigilância. `x` e `y` deixam de estar amarrados a qualquer raio constante. A única restrição geométrica, além do fecho da órbita, é uma restrição de trajeto de zona, o `ZoneDistanceComp` em `src/ode/loiter_ode_3d.py`. A distância ao quadrado ao centro da zona, `x² + y²`, tem de se manter dentro do círculo de raio `loiter.radius_r_loiter`, o mesmo raio já usado para derivar a duração fixa da volta. Dentro desse círculo o otimizador pode apertar a curva no arco virado ao sol e alargá-la no arco de regresso.

O fecho da órbita é uma ligação de periodicidade da fase para ela própria, com `traj.link_phases`, em que `x` e `y` finais são iguais aos iniciais. Não se fixa `x(0) = y(0) = 0`. Fixar o ponto de partida ao centro da zona forçaria o diâmetro inteiro da órbita fechada a caber dentro do raio da zona, quando deveria ser só o seu próprio raio em torno de um centro que o otimizador posiciona livremente. Ficaria quase duas vezes mais restritivo do que pretendido e levaria a uma inviabilidade numérica severa do IPOPT junto ao raio de zona exato.

Convenção de sinal de `panel_normal_vector`. Numa volta coordenada, `psi_dot = g tan(phi) / v` em `Kinematics3DComp`, e a componente horizontal da sustentação, que faz o avião guinar, aponta para o centro da volta. A normal do painel, `panel_normal_vector` em `src/physics/solar.py`, inclina-se por isso para o interior da volta. Verifica-se por integração direta da cinemática: a trajetória `x = R sin(psi), y = R (1 - cos(psi))` descreve um círculo centrado em `(0, R)`, na direção `(-sin(psi), cos(psi))` a partir de cada ponto. A convenção não muda a magnitude do ganho alcançável, por simetria do problema em `psi`. Garante, no entanto, que a órbita reportada aperta a curva do lado fisicamente esperado.

Envelope do ângulo de pranchamento limitado pela física. O valor de `phi` fica entre zero e `phi_max = arccos(1 / n_max)`, derivado do fator de carga máximo estrutural, `flight_envelope.load_factor_max_n`, o mesmo campo já usado pela Fase um. Para um `n_max` de 2, como no AtlantikSolar, o pranchamento pode ir até cerca de 60°, muito mais do que os poucos graus de uma órbita presa a um raio fixo. A velocidade acompanha, livre entre `v_min` e `v_max`, porque uma curva apertada precisa de mais velocidade para o mesmo raio. Na prática é o envelope de `CL`, e não o fator de carga estrutural, que acaba por limitar o pranchamento útil a uma dada velocidade.

Estimativa inicial: a própria volta de referência, na mesma malha. Semear um perfil de pranchamento assimétrico deliberado, em vez da referência pura, pode levar o IPOPT a um ótimo local genuíno mas pior do que a própria referência. `set_initial_guess`, em `src/phases/phase3_loiter_3d.py`, arranca por isso exatamente da volta de referência resolvida na mesma malha por `solve_reference_on_mesh`, com `phi` e `v` constantes e `x`, `y`, `psi` e `E` nos valores já resolvidos nessa malha. É um ponto admissível do problema completo por construção, e não uma perturbação arbitrária.

Driver: `pyOptSparseDriver` com IPOPT, por omissão nesta fase. A órbita de forma livre é mais não linear e tem mais liberdade do que uma órbita de raio fixo. Além disso, a restrição de zona fica ativa ao longo de um arco inteiro da órbita ótima, e não só num ponto. O SLSQP não consegue resolver um conjunto de restrições simultaneamente ativas deste tipo. A Fase três usa por isso o `pyOptSparseDriver` com IPOPT por omissão (ver `build_driver` em `src/run.py`), trocável por `--driver scipy`. O `hessian_approximation` fica em `limited-memory`, porque o OpenMDAO só fornece derivadas de primeira ordem ao driver. O `acceptable_tol` / `acceptable_iter` deixam o IPOPT aceitar um ponto prático assim que a violação de restrição fica pequena e estável. Sem isto insistiria em polir até ao ruído numérico junto ao limite da zona, o que podia levar milhares de iterações sem mudar o ganho de forma apreciável. Ver a secção de instalação do pyOptSparse/IPOPT abaixo.

O ganho medido é uma fração pequena da energia líquida total da volta. O driver da Fase três usa por isso uma tolerância mais apertada do que as outras fases, `1e-11` no SLSQP ou `1e-6` no IPOPT, em vez de `1e-6`/`1e-8` por omissão (ver `src/run.py`). Assim evita parar cedo demais numa região quase plana perto da volta de referência.

### Alvos de validação da Fase zero

A autonomia máxima publicada pela Parada, 7.5 horas no equinócio de março e cerca de 10 no de setembro (tabela 5.4 da tese), é uma autonomia limitada por armazenamento. A sua definição é difícil de replicar ao certo sem reproduzir exatamente o mesmo critério da tese. A Fase zero valida por isso contra grandezas inequívocas do modelo solar de céu limpo, já verificadas de forma independente. A condição de referência da Parada é Pampilhosa da Serra, 1300 m, turbidez de Linke 3, céu limpo:

- Pico de irradiância global horizontal ao meio-dia solar: cerca de 850 a 855 W/m² no equinócio de março, cerca de 990 W/m² em agosto.
- Irradiação diária, integral da irradiância ao longo do dia: cerca de 6.1 a 6.2 kWh/m²/dia no equinócio de março, cerca de 8.0 kWh/m²/dia em agosto.
- Potência de cruzeiro, já validada pelo ajuste do `C_D0` do LEEUAV: cerca de 61.5 W a 7.53 m/s.

O `resumo.json` da Fase zero reporta e compara o pico de irradiância e a irradiação diária simulados com os valores de referência do campo `validation_reference` do cenário (ver `config/scenario/validacao_parada.yaml`). A autonomia simulada continua no relatório, mas só como valor informativo. É o tempo máximo no ar a partir de uma descolagem ao amanhecer, uma definição diferente da autonomia máxima limitada por armazenamento da Parada, e por isso não é diretamente comparável às 7.5 horas publicadas.
## Simulação da excursão em plano vertical por integração para a frente

Além da escada de fidelidade, existe uma simulação da excursão em plano vertical que resolve as equações de estado por integração para a frente. É um problema de valor inicial verdadeiro, tratado com `scipy.integrate.solve_ivp`, e não a otimização por colocação direta da Fase um. Os estados e a dinâmica são exatamente os da Fase um (ver [`docs/formulacao_excursao.md`](docs/formulacao_excursao.md)). Os controlos, o coeficiente de sustentação e a potência elétrica, são aqui prescritos ao longo da trajetória em vez de otimizados. A simulação responde a um perfil de controlo dado e não procura o perfil ótimo.

A implementação está em `src/sim/excursion_forward.py`. O lado direito das equações, `excursion_rhs`, é Python puro, sem OpenMDAO nem Dymos. Usa as mesmas fórmulas de aerodinâmica e propulsão de `src/physics/aero.py` e `src/physics/propulsion.py`, reescritas em Python puro. Reutilizar os componentes OpenMDAO diretamente obrigaria a montar o grafo de componentes a cada avaliação do integrador adaptativo, e é esse custo que a reescrita evita.

### Perfil de controlo simples por omissão

`default_control_profile` prescreve o controlo em função da distância percorrida `x` e não do tempo. Fica assim ligado diretamente aos marcos geométricos da excursão da Fase um (ver a nota sobre `x` em `docs/formulacao_excursao.md`). O perfil tem três troços:

- cruzeiro de saída nivelado;
- planeio de descida até ao ponto de observação, em `x` igual a `r`, com o motor desligado;
- subida de regresso ao loiter, entre `x` igual a `r` e `2r`, com potência elevada até a altura voltar à altura de loiter.

Depois da subida, a aeronave nivela em cruzeiro pelo resto da distância. Sem realimentação, este nivelamento evita ultrapassar largamente a altura de loiter. A energia consumida na subida de regresso domina o custo total, tal como no critério de saída da Fase um.

### Verificação de consistência: reproduzir os controlos ótimos da Fase um

`simulate_from_phase1_solution` integra as equações de estado para a frente com os controlos já otimizados pela Fase um, lidos da solução de colocação convergida. `CL(t)` e `P(t)` são reconstruídos por `phase1_control_profile`, que usa um polinómio próprio por segmento de colocação Radau em vez de uma interpolação linear ou global. A razão é que cada segmento representa o controlo internamente por um polinómio próprio, com uma descontinuidade genuína entre segmentos. Ajustar esse mesmo polinómio aos nós de cada segmento reproduz essa representação fielmente (ver a nota de cabeçalho de `phase1_control_profile`).

Esta trajetória vem de um método de integração independente. Se bater com a solução de colocação da Fase um, as duas vias concordam e a dinâmica fica validada, que era o critério de saída pedido (ver `tests/test_excursion_forward.py`). A verificação compara dois resultados. A energia total consumida bate dentro de 1e-6 relativo. O interior da trajetória, até ao penúltimo nó único da timeseries da Fase um, bate dentro de uma tolerância folgada.

A verificação não compara o último nó exato. Na Fase um, um estado com `fix_final=True` (ver `src/phases/phase1_excursion.py`) tem o valor final extrapolado pela transcrição Radau a partir dos nós de colocação interiores. Nenhuma equação diferencial o impõe localmente. Por isso esse valor pode corresponder a uma manobra final abrupta, que a integração aberta dificilmente reproduz de forma independente da malha.

`T`, `D` e `L` recalculados em Python puro a partir de `CL`, `P` e `v` batem exatamente, nó a nó, com os valores da timeseries da Fase um. Isto confirma que a física partilhada está correta, e a energia integra-se corretamente. O último nó continua sensível por esta razão estrutural da transcrição e não por um erro de implementação.

### Visualizador

`src/sim/visualize_excursion.py` desenha a figura multi-painel da trajetória. O painel principal mostra a altura em função da distância ao loiter, com a descida até à observação e a re-subida de regresso. Os quatro painéis secundários, todos em função do tempo, mostram a velocidade, o ângulo de trajetória, a energia da bateria (onde a re-subida aparece como o custo dominante) e a potência elétrica.

`animate_excursion` acrescenta uma animação opcional do drone a percorrer a trajetória. Guarda-a como GIF pelo escritor Pillow do matplotlib, sem depender de ffmpeg.

### Como correr

```bash
python -m src.sim.excursion_forward --aircraft atlantiksolar --scenario excursao_base
python -m src.sim.excursion_forward --aircraft atlantiksolar --scenario excursao_base --reproduce-phase1
```

Os resultados vão para `results/<aeronave>_<cenário>_excursao_forward/` ou `results/<aeronave>_<cenário>_excursao_forward_phase1/`, com três ficheiros:

- `timeseries_forward.csv`: estados, controlos e forças ao longo do tempo;
- `trajetoria_forward.png`: a figura multi-painel;
- `resumo_forward.json`: a energia consumida e a duração da excursão.

## Bateria acoplada à massa e estudo de dimensionamento

### Acoplamento massa-energia

Aumentar a energia da bateria aumenta a sua massa, e o modelo tem de refletir isso. Sem este acoplamento, uma bateria maior seria energia de graça, o que é fisicamente falso, e não existiria nenhum ótimo de dimensionamento. O acoplamento está em `src/physics/battery.py`:

```
massa_bateria = energia / densidade_energetica
massa_total_nova = (massa_total − massa_bateria) + massa_bateria_nova
```

A densidade energética entra por um campo novo do YAML de aeronave, `battery.energy_density_wh_per_kg`, marcado com a fonte:

- AtlantikSolar: 251 W·h/kg, a especificação nominal da célula Panasonic NCR18650b já referida no comentário de `mass.battery_mass`.
- LEEUAV: 132.8 W·h/kg, calculado dividindo a `capacity_energy` pela `battery_mass`, ambas dadas pela tese da Parada, para a tecnologia LiPo Hyperion G3 VX 3S.

Quando o tamanho da bateria muda, a massa total muda. A aerodinâmica e o consumo dependem da massa através do coeficiente de sustentação de equilíbrio de voo nivelado (ver `src/ode/loiter_ode.py`) e do arrasto induzido, e mudam em conformidade.

### Estudo de dimensionamento

`src/sim/battery_sizing.py` varre o tamanho da bateria e calcula, para cada tamanho, três quantidades, reutilizando o modelo de energia já existente no motor:

- a energia de uma excursão, por integração para a frente com o perfil de controlo simples por omissão (ver a secção acima);
- a margem de persistência no loiter diário, que é o mínimo da energia da bateria ao longo de vinte e quatro horas de loiter solar a partir da descolagem ao amanhecer, menos a reserva mínima. Usa a simulação de balanço de energia da Fase zero, `src/phases/phase0_reproduce.py`, sem repetir a busca do melhor instante de descolagem, porque a descolagem ao amanhecer já é a escolha operacional documentada nessa fase;
- a capacidade de excursões noturnas, ou seja, quantas excursões a margem de persistência cobre. É zero se a margem for negativa, caso em que a aeronave nem sequer atravessa a noite.

O ótimo existe por dois efeitos opostos. Uma bateria pequena de mais não atravessa a noite: a margem é negativa e a capacidade de excursões noturnas é nula. Uma bateria grande de mais pesa mais. O coeficiente de sustentação de equilíbrio de voo nivelado cresce com a massa, e o arrasto induzido sobe de forma aproximadamente quadrática. A partir de certo ponto o consumo extra supera o que a energia solar do dia consegue cobrir, e a margem de persistência decresce.

Este compromisso, sozinho, engana. O acoplamento massa-energia deixa a massa crescer sem limite, e o ótimo encontrado pode ser fisicamente impossível. Sem restrição de viabilidade, o ótimo seria de cerca de 4700 W·h, uma bateria de 18.7 kg num avião de 6.93 kg, muito acima do que o airframe pode alguma vez levantar. Por isso o varrimento aplica duas restrições a cada tamanho de bateria:

- **Restrição estrutural, a que de facto limita.** A massa total, avião mais bateria, não pode exceder `mass.max_takeoff_mass`, um campo novo do YAML de aeronave. Para o AtlantikSolar o valor é 7.5 kg. Deriva da massa de projeto do JFR 81h, 6.93 kg, mais a carga máxima de payload referida nos artigos ETH Zurich, da ordem dos 7.5 a 8 kg. Adotou-se o limite inferior, por ser conservador, como pressuposto aceite (ESTIMATIVA estrutural). Para o LEEUAV o valor é 6.49 kg, obtido pela mesma margem estrutural proporcional aplicada à massa de projeto da tese da Parada, que não indica uma massa máxima de descolagem separada.
- **Condição de lift off, aerodinâmica, verificação secundária.** A velocidade de descolagem, ou de perda, é `v_lof = sqrt(2 m g / (rho S C_Lmax))`. Cresce com a massa e tem de ficar dentro do envelope de voo, `v_lof <= v_max`. Se não ficar, a aeronave não gera sustentação suficiente a nenhuma velocidade admissível. Esta condição, sozinha, é permissiva e deixa passar massas ainda grandes quando `v_max` é alto: para o AtlantikSolar, mesmo a 20 kg de massa total o `v_lof` fica bem abaixo de `v_max`, 20.8 m/s. Quem limita de facto é a restrição estrutural acima, mas o varrimento verifica as duas (ver `find_optimal_capacity` e `_liftoff_speed_m_s` em `src/sim/battery_sizing.py`).

Um tamanho de bateria que viole qualquer uma das duas fica marcado como infazível e fora da procura do ótimo. O resultado indica se o ótimo constrangido é interior, ainda longe do limite de massa máxima de descolagem, ou de canto, encostado a esse limite. No segundo caso, a aeronave já usa toda a bateria que o airframe permite.

Para o AtlantikSolar real com o cenário `loiter_verao`, um varrimento fino entre 0.15 e 1.5 vezes a capacidade original encontra o ótimo constrangido em **811.9 W·h**, muito perto da bateria real de 720 W·h. A massa total é 7.24 kg contra 7.5 kg máximos, com 9 excursões noturnas (ver `tests/test_battery_sizing.py`). O ótimo é interior, mas a capacidade de excursões noturnas satura em 9 a partir desse ponto e não sobe até ao limite de massa. O AtlantikSolar real está, portanto, muito perto do tamanho de bateria que o airframe comporta, e não a meio caminho de um ótimo muito maior.

### Como correr

```bash
python -m src.sim.battery_sizing --aircraft atlantiksolar --scenario loiter_verao
```

O intervalo por omissão do varrimento vai de 0.15 a 8 vezes a capacidade original. É largo de propósito, para cobrir baterias claramente inviáveis nas duas pontas, mas dá pouca resolução perto do limite de massa máxima de descolagem. Para uma leitura fina do ótimo junto a esse limite, usar `--max-factor` mais apertado, por exemplo `1.5`, com `--num-points` mais alto.

Os resultados vão para `results/<aeronave>_<cenário>_dimensionamento_bateria/`, com três ficheiros:

- `varrimento_bateria.csv`: uma linha por tamanho de bateria, incluindo a viabilidade de massa e de lift off de cada uma;
- `dimensionamento_bateria.png`: em cima, a capacidade de excursões noturnas contra o tamanho da bateria, com o ótimo assinalado e os tamanhos infazíveis marcados à parte. Por baixo, a margem de persistência e a massa total contra o tamanho da bateria, com a massa máxima de descolagem marcada;
- `resumo_dimensionamento.json`: o ótimo, se é interior ou de canto, e a tabela completa do varrimento.
## Tempo de resposta, Bloco D

A frase de topo do estudo de viabilidade é "N drones em M zonas garantem resposta em menos de T minutos, dado um raio de excursão r". O Bloco D, em `src/sim/response_time.py`, trata do **T** e de como ele depende de **r** e da hora do dia. É uma ferramenta complementar fora da escada de fidelidade, como a simulação por integração para a frente e o estudo de dimensionamento de bateria. O empilhamento de M zonas fica no Bloco C. A síntese do número de drones está em [`docs/sintese_viabilidade.md`](docs/sintese_viabilidade.md).

Para um drone em loiter no centro de uma zona, alertado para um alvo a uma distância de solo `r`, o tempo de resposta é

```
T(r) = t_comando + t_transito(r)
```

- **`t_comando`, a latência de rádio.** É o tempo entre a deteção emitir o alerta e a ordem de excursão chegar ao drone e ser reconhecida. Entra por um campo novo de cenário, `response.command_latency_s`, constante e marcado `ESTIMATIVA`. Nos cenários ilustrativos vale 30 s, uma ordem de grandeza para uma ligação além da linha de vista com retransmissão. O modelo não tem um termo dependente do alcance (ligação direta contra retransmissão); ver Limitações e pressupostos aceites.
- **`t_transito(r)`, o tempo de voo do loiter até à vertical do alvo.** Calcula-se por integração para a frente, reutilizando `excursion_forward.simulate_excursion` com um perfil de controlo de arranque, `dash_control_profile`. A ida é voada nivelada, à altura de loiter, a uma velocidade de dash que é uma fração de `v_max` dada por `response.dash_speed_fraction`. O regresso à estação faz-se à velocidade de loiter. `t_transito` é o instante em que a distância percorrida atinge `r`. A observação conta-se à altura de loiter: a descida até à altura de observação reduzida, para confirmar o foco, é uma fase seguinte e não entra no tempo de resposta. Por isso este perfil difere do perfil por omissão de `excursion_forward`, que desce ao ponto de observação e volta a subir. O perfil de dash mede a manobra de resposta, que é chegar depressa à vertical do alvo. O perfil por omissão mede a excursão de vigilância de rotina.

### O compromisso que o Bloco D expõe

Voar mais depressa encurta `T`, mas gasta mais energia por excursão. Isso reduz as excursões que o drone consegue fazer **de noite**. De dia o balanço solar cobre o consumo; de noite cada excursão consome a margem de persistência diária. O módulo varre por isso a velocidade de dash e reporta, para cada uma, três grandezas: `T(r)`, a energia de uma excursão completa a essa velocidade e a **capacidade de excursões noturnas**. Esta última é o piso da margem de persistência diária dividido pela energia da excursão. O cálculo reutiliza `battery_sizing._daily_persistence_margin_j` e o modelo de bateria acoplada à massa. A margem de persistência não depende da velocidade de dash, por isso calcula-se uma só vez.

**Numa aeronave solar a margem de propulsão é pequena, e a velocidade de dash útil satura cedo.** No AtlantikSolar, `power_max` são apenas 150 W contra 45 W de cruzeiro. O voo nivelado só é sustentável até cerca de 16.5 m/s. Acima disso a potência de dash satura em `power_max` e a velocidade estabiliza abaixo da pedida. O resultado assinala-o em `dash_power_saturated`. Para o AtlantikSolar real com o cenário `excursao_base` e `r` de 10 km:

- à velocidade de loiter, sem dash, `T` é **19.0 min** (30 s + 1110 s; o trânsito é aproximadamente `r` a dividir pela velocidade de loiter). Cada excursão custa 83 kJ e a margem de 381 kJ dá 4 excursões noturnas;
- ao dash nominal, `response.dash_speed_fraction` de 0.9 de `v_max`, pedem-se 18.7 m/s mas a saturação de potência deixa 16.2 m/s efetivos. `T` cai para **10.6 min** (30 s + 608 s). Cada excursão custa 133 kJ, mais 60 por cento, e a capacidade de excursões noturnas desce para 2;
- ao dash nominal, `T` cresce de forma aproximadamente linear com `r`, de cerca de 2.6 min a 2 km até 15.7 min a 15 km.

A dashar, o AtlantikSolar corta o tempo de resposta quase para metade, mas perde metade das excursões noturnas. Por muito que se peça, não passa dos 16.5 m/s.

### Como correr

```bash
python -m src.sim.response_time --aircraft atlantiksolar --scenario excursao_base
```

Escreve para `results/<aeronave>_<cenário>_tempo_resposta/` quatro ficheiros:

- `tempo_resposta_vs_velocidade.csv`: uma linha por velocidade de dash, com o tempo de resposta, a energia da excursão e a capacidade de excursões noturnas.
- `tempo_resposta_vs_raio.csv`: o tempo de resposta contra o raio, à velocidade de dash nominal.
- `tempo_resposta.png`: em cima, o tempo de resposta e a capacidade de excursões noturnas contra a velocidade de dash; em baixo, o tempo de resposta contra o raio.
- `resumo_resposta.json`: o número de topo ao raio e à velocidade de dash do cenário, com a nota de saturação de potência e de disponibilidade dia contra noite, mais as duas tabelas completas.

## Cobertura nacional, Bloco C

O Bloco C, em `src/sim/coverage.py`, é uma ferramenta complementar fora da escada de fidelidade. Fecha a frase de topo do estudo, "N drones em M zonas garantem resposta em menos de T minutos, dado um raio de excursão r", combinando o `T(r)` do Bloco D com um mapa de risco de incêndio de Portugal continental. A cadeia tem quatro passos:

1. **`r` a partir do orçamento de tempo de resposta.** Dado um alvo `target_response_time_min` no ficheiro de risco, inverte-se o `T(r)` do Bloco D (`src/sim/response_time.py`) para obter o maior `r` com `T(r)` menor ou igual ao alvo. `T(r)` cresce de forma monótona com `r`, por isso a inversão é uma interpolação da curva `T` contra `r`, feita em `radius_from_response_budget`.
2. **Campo de risco sobre Portugal continental.** É uma grelha lat-lon do ficheiro de risco, normalizada ao intervalo zero a um. Há dois tipos:
   - `parametric` (`config/risco/portugal_parametrico.yaml`): um valor de fundo mais focos gaussianos. A magnitude relativa segue grosseiramente a ordenação histórica de área ardida por região, com o interior centro e norte no topo e o litoral e o sul mais baixos. É **ilustrativo e não um mapa oficial**.
   - `pointfile` (`config/risco/portugal_icnf_areaardida.yaml`): lê um CSV de colunas `lat,lon,weight` e espalha cada ponto por um núcleo gaussiano de `pointfile_sigma_km`. **Este é o caminho de dados reais.** `data/build_risco_pontos.py` descarrega a Cartografia Nacional de Áreas Ardidas do ICNF (portal ArcGIS REST público, uma camada de polígonos por ano, 2011-2024) e reprojeta para WGS84 no servidor. Calcula o centróide de cada polígono e agrega numa grelha de 0.05° somando a área ardida (ha) como peso. O resultado é `data/risco_pontos.csv`. A proveniência está em `data/risco_pontos_fonte.md` (gerado). Os ficheiros de dados não são versionados: regenera-se com `python data/build_risco_pontos.py` (com rede) ou com `--from-raw` a partir do cache local.
3. **Colocação de zonas.** `greedy_weighted_cover` faz uma cobertura gulosa de discos de raio `r`, ponderada por risco vezes área de célula. Coloca repetidamente o centro de zona candidato que cobre mais risco por cobrir, até a fração de risco coberto atingir `covered_risk_target` ou deixar de haver ganho. Só se colocam estações em células com risco acima de `risk_threshold`, o que exclui o mar e as zonas de risco baixo. `M` é o número de zonas.
4. **Número de drones, com partilha de carga noturna.** A capacidade de excursões noturnas do Bloco D ao raio `r` é a capacidade **por drone**: quantas excursões noturnas completas a margem de persistência diária de um drone cobre. Uma zona com `k` drones em estação sustenta, por partilha de carga entre eles, `k` vezes essa capacidade numa noite. A estação de cada zona é então dimensionada para cobrir `expected_night_excursions_per_zone`: `drones_em_estação = max(baseline operacional, ⌈expected_night / capacidade_por_drone⌉)`. Soma-se a reserva de manutenção e indisponibilidade, `drones_per_zone_reserve`, e fica `N = M × (drones_em_estação + reserva)`. Se a capacidade por drone ao raio `r` for **zero**, nenhum drone atravessa a noite com margem para excursões e nenhum tamanho de frota resolve o problema. O resumo marca então `night_operations_infeasible_at_r` e a frota fica dimensionada só para cobertura de dia.

O ficheiro de risco não segue o esquema `value / units / source` dos ficheiros de aeronave e de cenário, porque descreve um campo espacial e uma lista de focos. É carregado sem validação de esquema e validado à mão em `_validate_risk_config`.

**Com o campo ilustrativo `portugal_parametrico`.** Para o AtlantikSolar real, cenário `excursao_base`, alvo de resposta de 20 min, o raio derivado é **19.3 km** (`T(r)` de 20.0 min, o orçamento é cumprido). A cobertura gulosa coloca **M = 32 zonas**, que cobrem **95.5 por cento** do risco ponderado. A 19.3 km cada drone sustenta só **1** excursão noturna, porque a margem de persistência diária (381 kJ) cobre uma saída. Assumem-se 2 por zona, por isso a estação de cada zona sobe de 1 para **2 drones** por partilha de carga, mais 1 de reserva: **N = M × 3 = 96 drones**.

**Com o campo de dados reais `portugal_icnf_areaardida`** (área ardida ICNF 2011-2024, `pointfile_sigma_km = 15`), o `r` é o mesmo, **19.3 km**, porque deriva do orçamento de tempo de resposta e não depende do campo de risco. A área ardida real está muito mais concentrada no Pinhal Interior, na Serra da Estrela e nas Beiras do que os focos largos do campo paramétrico. Bastam por isso **M = 18 zonas** para cobrir 95 por cento do risco ponderado. Com a mesma estação de 2 + 1 de reserva por zona, **N = M × 3 = 54 drones**. As zonas caem quase todas no interior centro-norte (lat 39,7-42, lon −8,5 a −7,3). Monchique, dominado por um único evento em 2018, fica fora dos 95 por cento e só entraria com `covered_risk_target ≈ 0,98`. `M` é moderadamente sensível ao alisamento: `pointfile_sigma_km` de 10 / 15 / 20 / 25 km dá `M` de 15 / 18 / 24 / 26, sempre com ~95 por cento coberto. Adotou-se 15 km, que está na ordem do tamanho de um complexo de incêndio.

**Para o LEEUAV real** a cobertura geográfica fecha de forma semelhante (`r` de 20,3 km, `M` de 19). A capacidade de excursões noturnas por drone ao raio derivado, porém, é **zero**: a bateria não atravessa a noite, o que é coerente com a Fase dois. O resumo marca `night_operations_infeasible_at_r`, porque nenhum tamanho de frota sustenta operação noturna a esse raio. A frota (`N = 38`, 1 + 1 por zona) fica dimensionada só para cobertura de dia. Com o AtlantikSolar a cobertura fecha e a frota é dimensionada para a expectativa de excursões noturnas. Com o LEEUAV a operação noturna é inviável a este raio por limitação de energia da plataforma e não por dimensionamento.

### Como correr

```bash
python data/build_risco_pontos.py                                    # gera data/risco_pontos.csv do portal ICNF (uma vez, com rede)
python -m src.sim.coverage --aircraft atlantiksolar --scenario excursao_base --risk portugal_icnf_areaardida
python -m src.sim.coverage --aircraft atlantiksolar --scenario excursao_base --risk portugal_parametrico
```

Escreve para `results/<aeronave>_<cenário>_<risco>_cobertura/` três ficheiros:

- `zonas.csv`: uma linha por zona, com a posição e o risco coberto.
- `mapa_cobertura.png`: o campo de risco com as zonas e os discos de raio `r` sobrepostos.
- `resumo_cobertura.json`: `r`, `M`, `N`, a fração de risco coberto, a nota de capacidade de excursões noturnas e a curva `T(r)` usada na inversão.

## Guiamento energético-consciente em laço fechado, Bloco B

O Bloco B, em `src/sim/guidance_policy.py`, é uma ferramenta complementar fora da escada de fidelidade. Implementa uma **lei de guiamento de realimentação** que decide a velocidade de loiter em função do estado de energia. A Fase dois, ao contrário, resolve offline um perfil de velocidade ótimo para um dia inteiro conhecido de antemão. O Bloco B integra para a frente em Python puro, sobre a mesma física de balanço de energia do `LoiterODE` e o mesmo modelo solar de céu limpo de `src/physics/solar.py`.

**Estado observado a cada passo:** a energia da bateria `E(t)`, a hora solar `t` e a previsão solar até ao fim da janela. A previsão é o modelo de céu limpo avaliado para a frente, opcionalmente com um `kc` de previsão distinto do `kc` real, para estudar a robustez a erro de previsão.

**Lei de controlo.** A cada passo calcula-se a **trajetória de energia requerida** `E_req(t)`, por passagem para trás a partir do fim da janela. É a energia mínima que a bateria tem de ter em `t` para, voando à velocidade de potência mínima `v_mp` sob a previsão, ficar acima da reserva `E_res` em todo o futuro até ao fim da janela. Com a margem `m(t) = E(t) − E_req(t)`:

- `m < m_low`: modo **poupança**. Voa a `v_mp` e **inibe excursões discricionárias**. As urgentes, de fogo, nunca são inibidas e não entram nesta lei;
- caso contrário: modo **nominal**. Voa a `v_loiter`, a velocidade de missão;
- histerese: só regressa a nominal quando `m` sobe confortavelmente acima de `m_low`.

**A lei nunca escolhe velocidade acima de `v_loiter`.** Por construção, não pode "exportar" o excedente das horas de saturação para velocidade ou alcance extra. Nas horas em que a bateria está cheia e o solar se perde, voar a `v_loiter` é a ação correta: é a velocidade de missão, e o consumo extra face a `v_mp` é coberto por sol que de outro modo seria desperdiçado. Abrandar aí só degradaria a vigilância, sem efeito na energia ao fim do dia. A energia da bateria é uma **restrição** (`E ≥ E_req`) e nunca um objetivo a maximizar.

**Comparação.** A política compara-se com dois planos, ambos executados sob o mesmo `kc` real. Um é o loiter a `v_loiter` fixa, o plano ingénuo. O outro é o melhor loiter a velocidade constante escolhido sobre a previsão, um ótimo offline leve com um grau de liberdade escalar em vez de um perfil.

### Resultado

| Caso | Resultado |
|---|---|
| **Nominal** (previsão = realidade), AtlantikSolar / `loiter_verao` | A política em laço fechado é **idêntica** ao plano ingénuo: mesma margem mínima (157 W·h), 100 % de vigilância. Resultado nulo, como esperado: o plano offline já é adequado quando a previsão acerta. |
| **Erro de previsão moderado** (`kc` 1.0 → 0.3-0.6) | O excedente de energia do AtlantikSolar absorve o erro; os dois planos continuam viáveis, a política não é precisa. |
| **Erro de previsão severo** (`equinocio_marco`, `kc` 1.0 → 0.21) | O plano ingénuo **viola a reserva** (−4 W·h); a política em laço fechado **mantém-se viável** (+1 W·h) abrandando para `v_mp` durante ~12 % das horas de sol, mantendo 88 % da vigilância. **É aqui que o laço fechado ganha valor.** |
| **Défice físico real**, LEEUAV / `loiter_verao` | Nenhum plano atravessa a noite. A política reduz o défice (−475 vs −804 W·h) abrandando quase todo o dia, mas não o fecha: falta de energia real, não um problema de guiamento. |

A banda onde a política ajuda de facto é **estreita**. Num airframe eficiente como o AtlantikSolar a curva de potência é rasa, e voar a `v_mp` em vez de `v_loiter` poupa muito pouca energia: `v_mp ≈ v_min`, poucos décimos de m/s abaixo de `v_loiter`. A alavanca de controlo, a velocidade dentro do envelope de loiter, tem pouca autoridade energética nesta plataforma. **No caso nominal a política em laço fechado não bate a otimização offline (resultado nulo). Só preserva a persistência que o plano ingénuo perde numa janela apertada de erro de previsão severo.** O valor prático está na inibição de excursões discricionárias sob stress de energia. Este balanço de loiter puro regista esse efeito, mas não o quantifica em detalhe.

### Como correr

```bash
python -m src.sim.guidance_policy --aircraft atlantiksolar --scenario loiter_verao
python -m src.sim.guidance_policy --aircraft atlantiksolar --scenario equinocio_marco --forecast-kc 1.0 --actual-kc 0.21
```

Escreve para `results/<aeronave>_<cenário>_guiamento/`:

- `serie_laco_fechado.csv`, `serie_velocidade_fixa.csv` e `serie_offline_melhor_v.csv`: os estados ao longo do dia, um ficheiro por política.
- `guiamento.png`: a energia da bateria e a velocidade de loiter das três políticas, com `E_req` e a reserva.
- `resumo_guiamento.json`: as métricas de cada política (viabilidade, margem mínima de energia, fração do dia à velocidade de missão, solar desperdiçado, comutações de modo) e o veredicto.
## Ambiente

O projeto usa Python 3.11. Recomenda-se conda por duas razões. O Dymos e o OpenMDAO têm dependências científicas que o conda resolve melhor do que o pip puro. E o driver opcional pyOptSparse com IPOPT só está disponível por conda-forge.

### Criar o ambiente com conda

```bash
conda env create -f environment.yml
conda activate uav-trajectory
```

O `environment.yml` cria um ambiente Python 3.11 e instala nele, por pip, as dependências de `requirements.txt`.

### Alternativa, sem conda

```bash
python -m venv .venv
source .venv/bin/activate  # no Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Instalar o Dymos

O Dymos e o OpenMDAO já constam de `requirements.txt` e ficam instalados pelos passos acima. Para confirmar a instalação:

```bash
python -c "import openmdao, dymos; print(openmdao.__version__, dymos.__version__)"
```

Este projeto foi validado com OpenMDAO 3.44 e Dymos 1.15, em Python 3.11.

### Driver opcional, pyOptSparse com IPOPT

Por omissão o motor usa o `ScipyOptimizeDriver` com SLSQP, que não tem dependências pesadas. Foi com este driver que a Fase um foi validada, e é ele que corre em todas as fases **exceto a Fase três**. A Fase três usa por omissão o `pyOptSparseDriver` com IPOPT. A órbita de forma livre, confinada a uma zona de vigilância, é mais não linear, e a restrição de trajeto fica ativa ao longo de um arco inteiro da órbita ótima. O SLSQP não chega para este problema (ver a nota da órbita de forma livre da Fase três acima). O `pyOptSparseDriver` com IPOPT também é mais robusto em problemas maiores. Para o usar, instale-o por conda-forge:

```bash
conda install -c conda-forge pyoptsparse cyipopt
```

A troca de driver faz-se num único ponto de configuração, a função `build_driver` em `src/run.py`, sem mexer na modelação das fases. A opção `--driver scipy` força o SLSQP mesmo na Fase três, mas o SLSQP não deve convergir na órbita de forma livre (ver a nota acima). A opção `--driver pyoptsparse` nas restantes fases usa o IPOPT em vez do SLSQP.

**Nota de ambiente Windows**: nalgumas instalações de numpy/MKL por conda-forge no Windows, `numpy.linalg.svd` crasha com uma exceção fatal do sistema operativo. O crash arrasta o relatório de escala automático do OpenMDAO e qualquer driver que dependa de LAPACK, SLSQP incluído. Por isso, todas as chamadas a `om.Problem()` neste repositório passam `reports=False` (ver `src/phases/*.py`). Se `numpy.linalg.svd` continuar a crashar numa matriz trivial, o BLAS/LAPACK do ambiente conda está desalinhado. Resolve-se trocando para o OpenBLAS: `conda install -c conda-forge "libblas=*=*openblas" "liblapack=*=*openblas"`.

## Como correr cada fase

O ponto de entrada é `src/run.py`, chamado como módulo a partir da raiz do repositório:

```bash
python -m src.run --aircraft leeuav --scenario validacao_parada --phase 0
python -m src.run --aircraft atlantiksolar --scenario excursao_base --phase 1
python -m src.run --aircraft leeuav --scenario excursao_base --phase 1 --driver pyoptsparse
python -m src.run --aircraft leeuav --scenario loiter_verao --phase 2
python -m src.run --aircraft atlantiksolar --scenario loiter_verao --phase 3
```

Argumentos principais:

- `--aircraft`: `leeuav`, `atlantiksolar`, ou o caminho para um ficheiro YAML de aeronave próprio.
- `--scenario`: o nome de um ficheiro em `config/scenario`, sem a extensão, ou um caminho direto. Na Fase zero usa-se `validacao_parada`, o cenário preparado na condição de referência exata da Parada, Pampilhosa da Serra (ver a nota de alvos de validação acima). Os cenários `equinocio_marco` e `equinocio_setembro` são ilustrativos e usam uma localização aproximada, não a da Parada. Na Fase três usa-se `loiter_verao`, o único cenário ilustrativo com o campo `loiter.radius_r_loiter` preenchido (ver a nota de cenário da Fase três acima).
- `--phase`: estão implementadas as fases `0`, `1`, `2` e `3`.
- `--driver`: `scipy` ou `pyoptsparse`. Por omissão é `scipy` (SLSQP), exceto na Fase três, que usa `pyoptsparse` (IPOPT); ver a nota de driver opcional acima. Não se aplica à Fase zero, que não otimiza nada (ver abaixo).
- `--num-segments`, `--transcription-order`: parâmetros da transcrição Radau. `num-segments` tem de ser par.
- `--skip-pair-validation`: salta a verificação de que `leeuav.yaml` e `atlantiksolar.yaml` são estruturalmente idênticos. É útil ao testar ficheiros de aeronave provisórios ou incompletos.

Os campos que uma fase consome nunca estão a `null`. Se algum faltar, `require_value` falha cedo e com uma mensagem clara (ver a tabela de parâmetros abaixo). Os testes automáticos, descritos mais abaixo, usam um ficheiro de aeronave sintético com todos os campos preenchidos. Assim validam o motor independentemente dos valores assumidos nos ficheiros reais.

### Fase zero, reprodução de autonomia

A Fase zero não otimiza nada. Integra a energia da bateria ao longo de vinte e quatro horas, com painel horizontal, céu limpo e velocidade fixa no valor de cruzeiro do cenário. O `LoiterODE` deriva internamente o coeficiente de sustentação de equilíbrio de voo nivelado (ver a nota sobre voo nivelado exato acima). A bateria do LEEUAV é pequena face ao consumo de cruzeiro, por isso procura-se o melhor instante de descolagem dentro do dia. A procura é discreta e não otimiza nenhum controlo de voo (ver a nota em `src/phases/phase0_reproduce.py`). Por causa dela, a corrida demora tipicamente dez a vinte segundos.

Escreve para `results/<aeronave>_<cenario>_fase0/`:

- `perfil_diario.csv`: a irradiância, a potência solar, a potência de saída e a energia da bateria ao longo do dia.
- `irradiancia_e_energia.png`: o perfil diário de irradiância e o de energia da bateria, com a reserva mínima marcada.
- `resumo.json`: o pico de irradiância e a irradiação diária simulados, comparados com os valores de referência do cenário, a potência e a velocidade de cruzeiro nominais, e a autonomia simulada com o instante de descolagem. Estes dois últimos valores são apenas informativos (ver a nota de alvos de validação acima).

### Fase dois, loiter solar otimizado

A Fase dois otimiza um loiter de vinte e quatro horas com painel horizontal e voo nivelado exato por construção (ver a nota acima). A altura de loiter é fixa e vem do cenário, em `loiter.altitude_h_loiter`. A velocidade é o único controlo de voo, e o coeficiente de sustentação é derivado internamente. O objetivo é maximizar a margem de energia líquida bruta, sem teto de capacidade. A altura não é variável de otimização (ver a nota acima sobre a altura de loiter fixa). Para estudar o compromisso entre altitude e energia, faz-se uma varredura de cenários com alturas fixas diferentes e compara-se a margem de energia entre corridas, em vez de deixar o otimizador escolher a altura. A fase corre automaticamente duas vezes: uma em céu limpo, com `kc` igual a um, e outra com um `kc` real climatológico ilustrativo (ver a nota de céu limpo e céu real acima).

Escreve para `results/<aeronave>_<cenario>_fase2/`:

- `timeseries_ceu_limpo.csv`: os estados e controlos ao longo do dia na corrida em céu limpo. Inclui os dois estados de energia, `E`, com teto de capacidade, e `E_margin`, sem teto.
- `energia_e_controlos.png`: a energia real da bateria e a margem bruta sem teto em céu limpo, a energia real em céu real, e os controlos otimizados em céu limpo.
- `resumo.json`: para céu limpo e para céu real, a energia inicial e final da bateria, a margem de energia diária bruta e o indicador de balanço favorável ou não. Inclui ainda o mínimo da energia real da bateria ao longo do dia, a folga face à reserva mínima, o segundo indicador (viabilidade do voo persistente nesse dia), a energia perdida por saturação da bateria e a altura de loiter usada. A energia final menos a inicial não serve de indicador de persistência. É sempre negativa ou nula, porque a bateria arranca cheia e nunca passa do teto de capacidade, mesmo com balanço favorável.

### Fase três, pranchamento assimétrico para o sol

A Fase três otimiza a órbita de forma livre, confinada à zona de vigilância, em duas posições do sol. Sol baixo é uma elevação de vinte graus, típica de manhã ou fim de tarde. Sol alto é uma elevação de sessenta graus, a do meio-dia de verão. A elevação alvo é convertida em hora solar local por `solar.time_for_target_elevation`. A expectativa física a validar é que o ganho do pranchamento seja maior a sol baixo do que a sol alto. A sol alto o painel já está bem orientado, e pranchar só custa arrasto (ver a nota de cenário da Fase três e a nota da órbita de forma livre acima). Se o ganho a sol baixo for apreciável, o benefício do pranchamento existe. Se ficar perto do ruído, mesmo com a forma livre e com o pranchamento a poder chegar a `phi_max`, o benefício é pequeno para um loiter de volta coordenada (ver o resultado abaixo).

Escreve para `results/<aeronave>_<cenario>_fase3/`:

- `timeseries_sol_baixo.csv` e `timeseries_sol_alto.csv`: os estados e controlos ao longo da volta otimizada, na malha mais fina com um ganho válido, em cada posição do sol. Incluem o ângulo de pranchamento `phi` e a posição `x`, `y`.
- `pranchamento_e_energia.png`: o perfil de pranchamento e a energia da bateria ao longo da volta, nas duas posições do sol.
- `resumo.json`: para cada posição do sol, a energia líquida otimizada, a energia líquida da volta de referência, o ângulo e a velocidade de referência e o ganho do pranchamento nessa malha. Inclui também o bloco `mesh_convergence`, com a tabela de convergência de malha e a conclusão para cada posição do sol (ver a metodologia abaixo).

#### Metodologia da comparação: referência e otimizada na mesma malha, e verificação de sanidade

A comparação mede a energia líquida da órbita otimizada e a da volta de referência em pé de igualdade, na mesma malha de colocação. A alternativa seria comparar a energia da órbita otimizada, obtida numa malha de colocação Radau grosseira, com a da volta de referência obtida por uma integração trapezoidal fina e quase exata (`reference_loiter_result`). Nesse caso, o "ganho" seria a diferença entre duas energias na ordem de milhares de joules. Ficaria dominado por erros de discretização de ordens de grandeza diferentes, e o seu sinal e magnitude dependeriam da malha. Deixaria de refletir a física do pranchamento assimétrico. A comparação, em `src/phases/phase3_loiter_3d.py`, assenta em três peças:

- **Referência e otimizada em pé de igualdade.** `solve_reference_on_mesh` resolve a mesma volta de referência, com `phi_ref` e `v_ref` constantes, como um problema de viabilidade. Aqui `phi` e `v` são parâmetros fixos do Dymos, não controlos livres. A transcrição Radau é a **mesma** da órbita otimizada, com o mesmo `num_segments` e `transcription_order`. `build_phase3_problem` usa este valor, obtido na mesma malha, como energia líquida de referência. O valor analítico de `reference_loiter_result` fica apenas como registo em `net_energy_j_analytic`. O limite superior da busca da velocidade de referência é `min(v_max, loiter.speed_v_loiter)`, e a referência respeita o envelope de `CL`. Sem isto, a volta de referência podia desenhar um círculo geometricamente maior do que a zona de vigilância, ou ter um `CL` ligeiramente acima de `cl_max`. Qualquer dos casos a tornava inadmissível para o problema completo.
- **O otimizador nunca fica pior do que a referência, por construção e por verificação.** A volta de referência, resolvida na mesma malha, é um ponto admissível do problema de otimização completo. `set_initial_guess` arranca o otimizador exatamente dessa referência: `phi` e `v` constantes, e `x`, `y`, `psi` e `E` com os valores já resolvidos nessa malha. Depois de o driver correr, `assert_optimized_not_worse_than_reference`, chamada de dentro de `bank_gain_j`, verifica explicitamente que a energia líquida otimizada não ficou abaixo da referência, a menos de uma tolerância pequena relativa à energia de referência. Se a verificação falhar, levanta um erro claro em vez de reportar um ganho sem significado. A verificação é necessária porque um otimizador local, mesmo a arrancar de um ponto admissível, não garante um ótimo local pelo menos tão bom. Com a aeronave e o cenário reais, o IPOPT chega a convergir (`Solve Succeeded`) para um ótimo local genuíno, mas pior do que a própria referência (ver a malha de 16 segmentos a sol baixo no resultado abaixo). `_run_phase3_optimization`, em `src/run.py`, trata esse caso como um ganho inválido nessa malha, e não como um erro fatal da corrida inteira. Antes de desistir da malha, tenta o refinamento sucessivo descrito a seguir.
- **Convergência de malha.** `_run_phase3_mesh_convergence`, em `src/run.py`, corre a Fase três com 10, 16 e 24 segmentos, em cada posição do sol. Se uma malha não produzir um ganho válido a partir da estimativa habitual, tenta-se de novo a partir da solução já convergida, com ganho válido, da malha anterior, interpolada para a malha nova (refinamento sucessivo). O ganho só se reporta como físico se cumprir duas condições. Tem de estabilizar entre as duas malhas convergidas mais finas, com mudança relativa pequena e o mesmo sinal. E **tem** de ficar acima de um piso de ruído de 0.1% da energia de referência, uma ordem de grandeza acima da tolerância aceitável do IPOPT. Um ganho que estabiliza mas fica na ordem de 0.001%, por exemplo, não conta como distinguível do ruído só por ser estável entre malhas.

#### Resultado, AtlantikSolar, `loiter_verao`

`python -m src.run --aircraft atlantiksolar --scenario loiter_verao --phase 3`, com IPOPT como driver (`pyOptSparseDriver`):

| Segmentos | Sol baixo, 20°, driver | Sol baixo, ganho válido | Sol baixo, ganho | Sol alto, 60°, driver | Sol alto, ganho válido | Sol alto, ganho |
|---|---|---|---|---|---|---|
| 10 | Solve Succeeded | sim | +41.28 J (+1.28%) | Solve Succeeded | sim | +0.16 J (+0.0011%) |
| 16 | Solve Succeeded | **não**, pior do que a referência | - | Solve Succeeded | sim | +0.16 J (+0.0011%) |
| 24 | Solve Succeeded | sim | +0.13 J (+0.0042%) | não convergiu | - | - |

**Sol baixo: o ganho não estabiliza com o refinamento da malha.** A 10 segmentos é +1.28%. A 16 segmentos o otimizador converge para um ótimo local pior do que a referência, e o ganho é inválido. A 24 segmentos desaba para +0.0042%, dentro do piso de ruído. O ganho de +1.28% a 10 segmentos resulta da malha grosseira e não tem origem física, pois não sobrevive ao refinamento.

**Sol alto: o ganho estabiliza, mas dentro do piso de ruído.** O ganho é +0.0011% tanto a 10 como a 16 segmentos. A mudança relativa entre as duas é de cerca de 3% e o sinal é o mesmo, mas o valor fica duas ordens de grandeza abaixo do piso de 0.1%.

**Nesta formulação, o benefício do pranchamento assimétrico não é distinguível de zero**, em nenhuma das duas posições do sol, e a comparação já mede física e não erro de discretização. A explicação mais provável é o arrasto induzido de pranchar. Ele sobe com o quadrado do fator de carga, `CD = CD0 + k CL²` com `CL` multiplicado por `n = 1/cos(phi)`. Num loiter de volta coordenada, esse custo cancela o ganho solar de reorientar o painel. Isto acontece mesmo com a órbita livre para se moldar ao sol dentro da zona de vigilância e com o pranchamento livre até `phi_max ≈ 60°`. O resultado não invalida a órbita de forma livre, que continua a ser a formulação correta, porque não prende artificialmente o pranchamento a um raio fixo. Mostra que o benefício que essa liberdade permitiria explorar não existe, ou é demasiado pequeno para se distinguir do ruído numérico desta transcrição.

### Fase um, excursão em plano vertical

Cada corrida escreve para `results/<aeronave>_<cenario>_fase1/`:

- `timeseries.csv`: os estados e controlos ao longo do tempo.
- `trajetoria_e_potencia.png`: um gráfico da trajetória (altura contra distância ao loiter) e um gráfico do perfil de potência.
- `resumo.json`: a energia total consumida e outros dados da corrida.

## Testes

```bash
pytest tests/
```

Os testes seguem esta ordem de dependência:

1. `tests/test_params.py`: os dois ficheiros de aeronave são estruturalmente idênticos e válidos. O validador falha cedo quando há campos em falta ou unidades inconsistentes.
2. `tests/test_aero.py`: sustentação, arrasto e fator de carga em pontos conhecidos. As derivadas analíticas são verificadas por complex step.
3. `tests/test_solar.py`: declinação nos solstícios e equinócios, altitude solar ao meio-dia, irradiância de céu limpo fisicamente plausível, potência nula de noite e derivadas por complex step. A comparação é feita contra os valores da tese da Parada, capítulo 5. O teste cobre o pico de irradiância e a irradiação diária na condição de referência da Parada, dentro de cinco por cento dos valores verificados de forma independente, no equinócio de março. Em agosto exige apenas a mesma ordem de grandeza. Cobre também o vetor do sol e o azimute (`sun_vector_earth_frame` e `solar_azimuth`): norma unitária e sentido físico do azimute em vários casos de referência. A normal do painel, `panel_normal_vector`, tem de se reduzir ao caso vertical a pranchamento nulo. A média do produto escalar ao longo de uma volta completa de rumo tem de ser igual a cosseno de phi vezes seno da elevação. Os restantes testes verificam a concavidade do cosseno, `time_for_target_elevation`, a difusa inclinada e as derivadas de `PanelNormalComp` e de `SolarPowerComp` com um painel inclinado, por complex step.
4. `tests/test_loiter_ode.py`: começa por `LevelFlightCLComp`. O voo nivelado é exato por construção e a sustentação calculada iguala o peso para qualquer velocidade, com derivadas verificadas por complex step. Segue-se o balanço de energia do loiter (aerodinâmica, potência solar e consumo), com derivadas verificadas por complex step ou por diferenças finitas, conforme o subsistema. O módulo testa ainda o limite de capacidade da bateria: a carga nunca ultrapassa a capacidade e, longe dela, não há limitação prática. A derivada do fator de aceitação de carga também é verificada por complex step. Por fim, testa a saída `P_net`, sem teto, que o segundo estado de energia da Fase dois usa.
5. `tests/test_loiter_ode_3d.py`: `BankedFlightCLComp` reduz-se ao `LevelFlightCLComp` a pranchamento nulo. Encadeado com `AeroComp`, dá `load_factor` igual a um sobre cosseno de phi, que é o custo do pranchamento. O módulo testa também `Kinematics3DComp`, a cinemática da volta coordenada, e o grupo `Loiter3DODE` completo. Neste, o fator de carga bate certo e a potência solar responde ao rumo quando o pranchamento é não nulo. As derivadas são verificadas por complex step ou por diferenças finitas, conforme o subsistema.
6. `tests/test_phase1.py`: a Fase um converge com o `ScipyOptimizeDriver`, SLSQP, e respeita as condições de fronteira e a condição de observação. A re-subida depois da observação é o termo de custo dominante.
7. `tests/test_phase0.py`: no cenário `validacao_parada`, a Fase zero reproduz o pico de irradiância e a irradiação diária de referência dentro de cinco por cento. A autonomia simulada fica apenas como valor informativo (ver a nota de alvos de validação acima). Estes testes correm a integração completa de vinte e quatro horas para vários instantes de descolagem candidatos, por isso demoram mais do que os restantes.
8. `tests/test_phase2.py`: a Fase dois converge com o ficheiro sintético. Respeita o envelope de coeficiente de sustentação e os limites de caixa, com a altura de loiter fixa no valor do cenário. Um `kc` real nunca dá mais energia do que o céu limpo. O módulo inclui um teste de convergência com aeronave e cenário reais, AtlantikSolar e `loiter_verao`. Exige modo de saída 0 do SLSQP em céu limpo e em céu real, verificado pelo `exit_status` do OpenMDAO e pelo estado bruto devolvido pelo SciPy (ver a nota sobre voo nivelado e objetivo sem saturação acima).
9. `tests/test_phase3.py`: a Fase três converge com o ficheiro sintético, com IPOPT resolvido ou resolvido a nível aceitável. A órbita fecha, em posição e em rumo, e os limites de caixa são respeitados. O ganho do pranchamento é maior a sol baixo do que a sol alto, com o ganho a sol alto perto de zero. Esta é a assinatura física central da Fase três. O módulo inclui a verificação de sanidade da comparação: a energia otimizada nunca fica abaixo da referência para além de uma tolerância pequena (`assert_optimized_not_worse_than_reference`). Inclui também um teste do mecanismo de convergência de malha com refinamento sucessivo e um teste de convergência com aeronave e cenário reais, AtlantikSolar e `loiter_verao`, com IPOPT, no mesmo padrão da Fase dois. A metodologia da comparação e o resultado de convergência de malha estão na secção da Fase três acima. **Todos os testes desta fase usam o `pyOptSparseDriver` com IPOPT (a órbita de forma livre não converge com SLSQP). Por isso o módulo inteiro é saltado com `pytest.importorskip("pyoptsparse")`, com razão explícita, quando o pacote opcional não está instalado; sem ele a suite fica em passados e um único skip, sem falhas.**
10. `tests/test_excursion_forward.py`: o perfil de controlo simples por omissão produz uma trajetória fisicamente plausível, dentro do envelope de voo. A integração para a frente com os controlos já otimizados pela Fase um bate com a solução de colocação dentro de tolerância, que é o critério de saída pedido para a simulação por integração para a frente. O último nó da timeseries fica excluído desta comparação por razões estruturais da transcrição Radau, e não por erro de implementação (ver a secção [Simulação da excursão em plano vertical por integração para a frente](#simulação-da-excursão-em-plano-vertical-por-integração-para-a-frente) acima).
11. `tests/test_visualize_excursion.py`: teste de fumo. A figura multi-painel e a animação opcional escrevem ficheiros não vazios sobre um resultado de simulação válido.
12. `tests/test_battery.py`: o acoplamento massa-energia da bateria. A massa da bateria bate com a energia a dividir pela densidade energética, e a massa total sobe corretamente quando a energia da bateria sobe. Este é o requisito central do acoplamento.
13. `tests/test_battery_sizing.py`: o estudo de dimensionamento da bateria, com o AtlantikSolar real e o cenário `loiter_verao`. Confirma que nenhum tamanho de bateria marcado feasível excede `mass.max_takeoff_mass`. Confirma que a condição de lift off, isolada da restrição de massa, recusa uma massa cuja velocidade de perda ultrapasse `v_max`. Confirma que o campo `mass.max_takeoff_mass` existe nas duas aeronaves e é maior do que a massa de projeto. Confirma ainda que o ótimo constrangido do AtlantikSolar cai perto da bateria real, 720 W·h, e muito longe do ótimo de 4700 W·h que a varredura sem restrição de massa encontrava (ver a nota de restrições na secção [Bateria acoplada à massa e estudo de dimensionamento](#bateria-acoplada-à-massa-e-estudo-de-dimensionamento) acima).
14. `tests/test_response_time.py`: o Bloco D, tempo de resposta (ver a secção [Tempo de resposta, Bloco D](#tempo-de-resposta-bloco-d) acima). Confirma que o bloco `response` existe, com as unidades certas, em todos os cenários que o Bloco D usa. Confirma que `t_transito` cresce de forma estrita com o raio de excursão. Confirma que a velocidade de dash igual à de loiter se reduz a voo nivelado a essa velocidade, com `t_transito` perto de `r` a dividir pela velocidade de loiter. Com o AtlantikSolar real e o cenário `excursao_base`, confirma que dashar mais depressa nunca aumenta o tempo de resposta nem a capacidade de excursões noturnas. Confirma também que o número de topo para `r` de 10 km cai numa banda de minutos a poucas dezenas de minutos.
15. `tests/test_coverage.py`: o Bloco C, cobertura nacional ponderada por risco (ver a secção [Cobertura nacional, Bloco C](#cobertura-nacional-bloco-c) acima). Confirma a geodesia de haversine. Confirma que o campo de risco parametrico fica normalizado no intervalo zero a um, com o máximo nos focos. Confirma que um `pointfile` de colunas `lat,lon,weight` produz um campo com o máximo perto do ponto. Confirma que a cobertura gulosa atinge a fração alvo de risco e coloca todos os centros de zona em células acima do limiar, e que um raio de cobertura maior nunca exige mais zonas. A estação de cada zona é dimensionada por partilha de carga noturna para cobrir `expected_night_excursions_per_zone`, nunca abaixo do baseline operacional. Quando a capacidade por drone ao raio `r` é zero, o teste verifica que se marca `night_operations_infeasible_at_r`. O raio derivado da inversão do `T(r)` tem de cumprir o orçamento de tempo de resposta sem o exceder. Por fim, o ficheiro de risco de dados reais `portugal_icnf_areaardida.yaml` tem de validar como `pointfile` e, quando o CSV do ICNF já foi gerado, produzir um campo com o máximo no interior centro.
16. `tests/test_guidance_policy.py`: o Bloco B, política de guiamento energético-consciente em laço fechado (ver a secção [Guiamento energético-consciente em laço fechado, Bloco B](#guiamento-energético-consciente-em-laço-fechado-bloco-b) acima). Confirma que `v_mp` fica no envelope e é a velocidade mais barata. Confirma que a trajetória de energia requerida `E_req` tem piso na reserva e um pico antes do fim para cobrir a noite. No caso nominal o resultado é nulo: a política coincide com o plano ingénuo. Sob erro de previsão severo, a política mantém a persistência que o plano de velocidade fixa perde. A lei nunca escolhe velocidade acima de `v_loiter`, o que é uma garantia estrutural, e não há comutação rápida de modo. No défice físico real do LEEUAV, a política reduz o défice mas não o fecha.

Os testes da Fase um, da Fase dois e da Fase três usam ficheiros sintéticos em `tests/fixtures/`, `aircraft_test.yaml` e `scenario_test.yaml`. Têm todos os campos preenchidos e margem folgada face aos limites da aeronave. Assim, a convergência não depende dos valores assumidos dos ficheiros reais nem de um ajuste fino perto da fronteira de viabilidade. Os testes da Fase zero usam o LEEUAV real, porque o objetivo é validar o modelo solar contra grandezas de referência dessa aeronave e localização. Os testes de convergência reais da Fase dois e da Fase três usam o AtlantikSolar e não o LEEUAV (ver a nota sobre voo nivelado e objetivo sem saturação acima). O teste do estudo de dimensionamento da bateria também usa o AtlantikSolar real, com o cenário `loiter_verao`, pela mesma razão: é a única combinação já validada no motor como capaz de loiter solar persistente de vinte e quatro horas. Sem ela, a capacidade de excursões noturnas ficaria sempre nula e o ótimo não teria como cair no interior do varrimento.

## Tabela de parâmetros das duas plataformas

Fonte primária: para o AtlantikSolar, os artigos do ETH Zurich (Oettershagen et al., referidos abaixo como JFR 81h); para o LEEUAV, a tese de mestrado da Parada, 2016. Os valores exatos, com a citação completa campo a campo, estão nos comentários de `config/aircraft/atlantiksolar.yaml` e `config/aircraft/leeuav.yaml`. Os dois ficheiros têm exatamente os mesmos campos e unidades, o que `tests/test_params.py` verifica.

**Aviso**: a potência de cruzeiro de 61.5 W é do LEEUAV e não do AtlantikSolar. Para o AtlantikSolar a referência é 45 W nominais. Trocar estes dois números sobrecarrega qualquer cálculo de autonomia em cerca de 35 por cento.

Nos ficheiros de aeronave, o campo `source` marca a origem de cada valor. Um valor bibliográfico traz a referência. Um valor derivado ou assumido traz `ESTIMATIVA`, `ASSUNCAO` ou `AJUSTADO`. `require_value` falha alto se um campo estiver a `null`, mas nenhum campo consumido por uma fase que hoje corre está a `null` (ver a nota no fim desta secção).

### Geometria, massa, aerodinâmica

| Campo | AtlantikSolar | LEEUAV | Origem |
|---|---|---|---|
| Envergadura | 5.69 m | 5.0 m | JFR 81h / Parada §3.3 |
| Área alar S | 1.735 m² | 1.67 m² | JFR 81h (corda × envergadura) / Parada (167 dm²) |
| Massa total de projeto | 6.93 kg | 6.0 kg | JFR 81h / Parada tab. 3.19 |
| Massa da bateria | 2.92 kg | 0.702 kg | JFR 81h / Parada tab. 3.19 |
| Massa máxima de descolagem | 7.5 kg | 6.49 kg | **ESTIMATIVA estrutural** (ver tabela de pressupostos) |
| C_D0 | 0.01837 | 0.047 | XFoil MH139-F + parasita JFR eq. 8 / **AJUSTADO** p/ reproduzir 56.3 W de propulsão de cruzeiro (Parada tab. 5.8) |
| k (arrasto induzido) | 0.0187 | 0.026 | 1/(π·e·λ), e/λ do JFR eq. 9 / do λ≈15 da Parada |
| C_L mín | 0.0 | 0.0 | **ESTIMATIVA operacional** |
| C_L máx | 1.17 | 1.6 | equilíbrio à v. de perda (JFR) / C_Lmax 3D (Parada) |
| Densidade do ar de referência | 1.225 kg/m³ | 1.085 kg/m³ | nível do mar / 1300 m (altitude de ensaio da Parada) |

### Propulsão, bateria, envelope

| Campo | AtlantikSolar | LEEUAV | Origem |
|---|---|---|---|
| η_p propulsivo | 0.62 | 0.559 | JFR (η_prop) / Parada tab. 4.7 (cruzeiro) |
| Potência elétrica máxima | 150 W | 410.3 W | **ESTIMATIVA** nas duas (LEEUAV = potência de subida da Parada tab. 5.8, tomada como teto) |
| Capacidade da bateria | 720 W·h | 93.24 W·h | JFR 81h / Parada tab. 5.6 |
| Energia inicial E_0 | carga cheia | carga cheia | **ASSUNCAO** (a rever conforme o cenário) |
| Reserva E_res | 20 % da capacidade | 20 % da capacidade | **ASSUNCAO** (critério de segurança) |
| Densidade energética da bateria | 251 W·h/kg | 132.8 W·h/kg | célula NCR18650b / calculado de capacidade ÷ massa |
| v_min, v_max | 7.4, 20.8 m/s | 6.4, 21.0 m/s | v_min: perda (JFR) / **ESTIMATIVA**; v_max: **ESTIMATIVA** nas duas |
| γ_min, γ_max | ∓15° | ∓15° | **ESTIMATIVA operacional** |
| n_max (fator de carga) | 2.0 | 2.5 | **ESTIMATIVA estrutural** |
| h_min, h_max | 100, 3000 m | 100, 2000 m | **ESTIMATIVA operacional**, dependente do cenário |

### Solar

| Campo | AtlantikSolar | LEEUAV | Origem |
|---|---|---|---|
| Área de painéis | 1.4 m² | 0.80 m² | JFR 81h / Parada §3 |
| Potência de pico do painel | 280 W | 180 W | JFR 81h / **ESTIMATIVA** (área × 1000 × η_célula) |
| Eficiência de célula | 23.5 % | 22.6 % | JFR 81h / Parada (SunPower C60) |
| η por área do array | 0.200 | 0.20 | JFR 81h / Parada tab. 5.1 |
| camber | 0.958 | 0.90 | medido (hardware, 2020) / Parada tab. 5.1 |
| mppt_tracking | 0.97 | 0.92 | escalar conservador (hardware) / Parada tab. 5.1 |
| temperature_derate | 0.90 | 1.0 | **ESTIMATIVA** / neutro (já em η por área na Parada) |
| conversion (buck) | 0.93 | 1.0 | **ESTIMATIVA/PROVISORIO** (buck por medir) / neutro (já na cadeia da Parada) |

### Desempenho de referência (Fase zero, informativo)

| Campo | AtlantikSolar | LEEUAV | Fonte |
|---|---|---|---|
| Potência de cruzeiro nominal | 45 W (banda 40-46) | 61.5 W | JFR 81h / Parada tab. 5.8 |
| Velocidade de cruzeiro | 8.6 m/s (banda 8.3-9.0) | 7.53 m/s | JFR 81h / Parada |
| Envelope de velocidade global | 30-75 km/h | `null` (não dado como banda) | JFR 81h |
| Potência de subida | `null` (não consultada) | 410.3 W | Parada tab. 5.8 |
| Altitude de referência do ensaio | `null` (não consultada) | 1300 m | Parada |
| Autonomia de referência, informativa | `null` (não consultada) | 7.5 h (março); ~10 h (setembro) | Parada |


### Limitações e pressupostos aceites

**Todos os valores desta secção são pressupostos aceites do estudo, tal como estão.** As conclusões da síntese são condicionais a estes valores. As etiquetas `ESTIMATIVA`, `ASSUNCAO` e `PROVISORIO` nos YAML e comentários ficam como registo de proveniência e leem-se como "pressuposto aceite". Para trocar um valor basta editar o YAML e voltar a correr as ferramentas.

Limitações do estudo:

- A Fase três otimiza uma única volta, com o sol numa posição fixa. O dia inteiro, com o perfil de pranchamento a variar com o sol, não é otimizado.
- A varredura externa da altura de loiter da Fase dois não está implementada. A altura é um parâmetro de cenário.
- A latência de rádio é um valor constante (`response.command_latency_s`). Não há modelo de datalink nem termo dependente do alcance.
- O âmbito da observação é o modelado: a descida de confirmação do foco não entra no tempo de resposta.
- O mapa de risco usa a área ardida histórica do ICNF. Outros campos, como a carta de perigosidade de incêndio rural ou as AIGP da DGT, não foram cruzados.
- A política de guiamento em laço fechado não quantifica o efeito da inibição de excursões discricionárias sob stress de energia.

A tabela seguinte lista todos os campos que não vêm de bibliografia e que alguma fase ou ferramenta que hoje corre consome. Nenhum está a `null`. Todos têm um valor de trabalho marcado no `source` do YAML.

| Campo | Valor | Onde entra | Base do valor | Efeito de estar errado |
|---|---|---|---|---|
| `mass.max_takeoff_mass` | AS 7.5 / LEEUAV 6.49 kg | restrição estrutural em `battery_sizing` | massa de projeto + payload máx. (ETH); margem proporcional (LEEUAV) | desloca o ótimo de bateria e o veredicto interior/canto |
| `propulsion.power_max` (AtlantikSolar) | 150 W | teto de potência nas Fases 1-3 e no dash do Bloco D | estimativa (subida ≫ 45 W de cruzeiro) | limita a velocidade de dash útil e o T mínimo; LEEUAV usa os 410.3 W citáveis da Parada |
| `solar.temperature_derate` (AtlantikSolar) | 0.90 | fator da cadeia solar (Fase 2/3, persistência do Bloco C/D) | marcador até haver função da temperatura de célula | escala ~linear a energia solar recolhida |
| `solar.conversion` (AtlantikSolar) | 0.93 | fator da cadeia solar (idem) | limite superior otimista até medir o conversor buck | idem |
| `system.constant_load_power` | 5.0 W (cenários) | carga de sistema constante (Fase 0/2, persistência) | ordem de grandeza de aviónica+payload de UAV pequeno | desloca a margem de persistência diária e a capacidade de excursões noturnas |
| `response.command_latency_s` | 30 s (cenários) | termo fixo de `T(r)` no Bloco D | ordem de grandeza para ligação além da linha de vista com retransmissão | soma constante a T; a 20 min de alvo pesa ~2.5 % |
| `response.dash_speed_fraction` | 0.9 (cenários) | ponto nominal de dash do Bloco C/D | dash perto do envelope sem o encostar | escolhe o ponto nominal na curva T-vs-velocidade, que é varrida por inteiro |
| Envelope operacional | `cl_min=0`, `γ=∓15°`, `n_max`, `h_min/h_max`, `v_max` | limites de caixa das Fases 1-3 | escolhas operacionais convencionais | limites folgados nos casos ilustrativos; a apertar num caso de estudo real |
| `battery.initial_energy_e0`, `reserve_energy_e_res` | carga cheia, 20 % | fronteiras de energia das Fases 1-3 | convenção operacional | deslocam a folga de reserva, não a física |

Os campos seguintes estão a `null` (`PROVISORIO`) e nenhuma fase em execução os consome, por isso não bloqueiam nada: `reference_performance.{climb_power_nominal, reference_altitude, endurance_reference_a, endurance_reference_b}` do AtlantikSolar e `reference_performance.{cruise_power_band_*, cruise_speed_band_*, flight_envelope_speed_*_kmh}` do LEEUAV. O único consumidor de um destes é o resumo da Fase zero em `src/run.py` (`endurance_reference_a`), que só corre para o LEEUAV. Apontá-lo ao AtlantikSolar faz `require_value` falhar alto, de propósito. Os campos do AtlantikSolar poderiam vir dos artigos do ETH (voo de 81 h, altitude dos ensaios em Rafz). Nenhum condiciona um resultado.

A autonomia de referência fica como valor informativo no relatório da Fase zero e não serve de alvo de validação (ver a nota de alvos de validação acima).

Os nomes de campo exatos, as unidades e o texto completo da fonte de cada valor estão nos comentários de `config/aircraft/atlantiksolar.yaml` e `config/aircraft/leeuav.yaml`. Os dois ficheiros têm exatamente os mesmos campos e unidades e só os valores mudam, o que `tests/test_params.py` verifica.

### Campos de cenário, ambiente solar e sistema

Além da data, da latitude e da longitude, que a Fase um já usa, os ficheiros de cenário em `config/scenario/` têm dois blocos adicionais, usados pelas Fases zero e dois:

| Campo | Descrição | Valor ilustrativo |
|---|---|---|
| `solar_environment.linke_turbidity_tlk` | Turbidez de Linke TLK, ordem de grandeza para céu limpo em Portugal continental | 3.0 |
| `solar_environment.clearness_index_kc` | Índice de céu limpo climatológico, 1 para céu limpo | 1.0 |
| `system.constant_load_power` | Carga elétrica constante de sistema, aviónica e payload, ESTIMATIVA | 5.0 W |
| `validation_reference.peak_irradiance_reference` | Pico de irradiância global horizontal de referência, ao meio-dia solar, opcional | 853.0 W/m² |
| `validation_reference.daily_irradiation_reference` | Irradiação diária de referência, opcional | 6.16 kWh/m² |
| `loiter.radius_r_loiter` | Raio nominal do loiter de vigilância, usado só pela Fase três para derivar a duração fixa da volta, distinto de `excursion.radius_r`, ver a nota de cenário da Fase três acima | 100.0 m |

`config/scenario/validacao_parada.yaml` é o cenário preparado para a validação da Fase zero. Reproduz a condição de referência exata da Parada: Pampilhosa da Serra, 1300 m, com a altura e a velocidade de loiter na condição de ensaio de cruzeiro do LEEUAV. Tem o bloco `validation_reference` com os alvos de pico de irradiância e irradiação diária (ver a nota de alvos de validação acima). `config/scenario/equinocio_marco.yaml` e `config/scenario/equinocio_setembro.yaml` são cenários ilustrativos. Usam uma localização aproximada em vez da localização exata da Parada e não têm o bloco `validation_reference`. `config/scenario/loiter_verao.yaml` é o único cenário ilustrativo com `loiter.radius_r_loiter` preenchido, para a Fase três.

## Estrutura do repositório

```
uav-trajectory/
├── config/
│   ├── aircraft/          # parâmetros de aeronave, um YAML por plataforma
│   ├── risco/             # campos de risco de incêndio, paramétrico e ICNF
│   └── scenario/          # parâmetros de cenário, data, local, excursão, loiter
├── data/                  # dados externos e script de geração do risco ICNF, ver data/README.md
├── src/
│   ├── io/                # carregamento e validação de parâmetros YAML
│   ├── physics/           # componentes OpenMDAO puros, aerodinâmica, propulsão, solar, bateria
│   ├── phases/            # montagem de cada fase da escada de fidelidade
│   ├── ode/               # sistemas de equações diferenciais por fase
│   ├── sim/               # integração para a frente, visualizador, dimensionamento da bateria,
│   │                      # tempo de resposta, cobertura nacional, guiamento em laço fechado
│   └── run.py             # ponto de entrada de linha de comando
├── tests/                 # testes automáticos e fixtures sintéticas
├── results/               # saídas de cada corrida, ignorado pelo git
└── docs/
    ├── formulacao_excursao.md     # formulação matemática da Fase um
    ├── sintese_viabilidade.md     # conclusão do estudo
    └── sistemas_ode_jacobianos.pdf
```

`src/phases/phase3_loiter_3d.py` implementa a Fase três, a otimização central do estudo, sobre o `Loiter3DODE` de `src/ode/loiter_ode_3d.py` (ver a nota de cenário da Fase três acima).

Os artefactos de tempo de execução (diretórios `*_out` do OpenMDAO e Dymos, `__pycache__` e `.pytest_cache`) estão cobertos por `.gitignore` e não são versionados.
