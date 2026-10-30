# Formulação da Fase um, excursão em plano vertical

Este documento descreve a formulação matemática completa da Fase um do motor de otimização de trajetória, implementada em `src/phases/phase1_excursion.py` e `src/ode/excursion_ode.py`. As restantes fases da escada de fidelidade estão descritas no README.

## Objetivo do voo

Um UAV solar parte de um loiter de vigilância a altura e velocidade constantes, faz uma excursão em plano vertical até um ponto de observação a uma distância horizontal `r` do loiter, desce para observar o alvo a uma altura no máximo `h_obs`, e regressa ao mesmo loiter. O objetivo é minimizar a energia elétrica consumida nessa excursão.

## Problema de controlo ótimo

O problema é transcrito por colocação direta, usando o Dymos sobre o OpenMDAO. A transcrição usada é Radau, com um número par de segmentos, pela razão explicada mais abaixo, na secção sobre a condição de observação.

### Estados

Cinco estados, todos em função do tempo:

- `x`, posição horizontal, em metros. Ver a nota importante sobre o significado de `x` mais abaixo.
- `h`, altura, em metros.
- `v`, velocidade aerodinâmica, em metros por segundo.
- `gamma`, ângulo de trajetória, em radianos.
- `E`, energia da bateria, em joules.

### Controlos

Dois controlos, ambos em função do tempo:

- `C_L`, coeficiente de sustentação, adimensional.
- `P`, potência elétrica, em watts.

### Tempo

O tempo final é livre. O tempo inicial é fixo em zero.

### Dinâmica

Modelo de ponto-massa em plano vertical:

```
x_dot = v cos(gamma)
h_dot = v sin(gamma)
v_dot = (T - D) / m - g sin(gamma)
gamma_dot = (L - m g cos(gamma)) / (m v)
E_dot = -P
```

### Forças e empuxo

```
L = 0.5 rho v^2 S C_L
D = 0.5 rho v^2 S C_D
C_D = C_D0 + k C_L^2
T = eta_p P / v
```

onde `m` é a massa, `g` a gravidade, `rho` a densidade do ar de referência, `S` a área alar, `C_D0` o arrasto parasita, `k` o fator de arrasto induzido, e `eta_p` a eficiência propulsiva agregada, de potência elétrica a potência propulsiva. Todos estes valores vêm do ficheiro YAML de aeronave e nenhum está fixo no código.

### Fator de carga

```
n = L / (m g)
```

Calculado no componente `AeroComp`, usado como restrição de trajeto.

### Custo

Minimizar a energia elétrica consumida:

```
J = integral de P dt
```

Como `E_dot = -P`, a energia consumida é `E` inicial menos `E` final. Com `E` inicial fixo pela condição de fronteira, minimizar o consumo equivale a maximizar `E` final. O objetivo está implementado assim: `phase.add_objective('E', loc='final', ref=-E_0)`. O `ref` negativo inverte o sentido da minimização para maximizar `E` final e, ao mesmo tempo, normaliza a escala do objetivo.

### Restrições de trajeto

Ao longo de todo o voo:

- `E` maior ou igual à reserva `E_res`.
- `v` entre `v_min` e `v_max`.
- `gamma` entre `gamma_min` e `gamma_max`.
- valor absoluto de `n` menor ou igual a `n_max`.

As três primeiras estão implementadas como limites de caixa diretamente nos estados correspondentes, o que em colocação direta é equivalente a uma restrição de trajeto, aplicada em todos os nós da malha. A quarta, sobre o fator de carga, que não é um estado mas uma saída do ODE, está implementada como uma restrição de trajeto explícita, `phase.add_path_constraint('load_factor', ...)`.

### Restrições de fronteira

Partida do loiter:

- `x` igual a zero.
- `h` igual a `h_loiter`.
- `v` igual a `v_loiter`.
- `gamma` igual a zero.
- `E` igual a `E_0`.

Regresso ao loiter:

- `h` igual a `h_loiter`.
- `v` igual a `v_loiter`.
- `gamma` igual a zero.
- `E` livre, acima da reserva.
- `x` igual a `2r`, ver a nota sobre o significado de `x` abaixo.

### Limites de caixa

- `h` entre `h_min` e `h_max`.
- `C_L` entre `C_L_min` e `C_L_max`.
- `P` entre zero e `P_max`.

## Nota importante: `x` é distância percorrida, não posição com sinal

A dinâmica dada, `x_dot = v cos(gamma)`, com `gamma` limitado a um intervalo realista de ângulo de trajetória, longe de mais ou menos noventa graus, tem sempre `cos(gamma)` positivo. Logo `x` é não decrescente ao longo de toda a fase, porque estas equações não têm nenhum mecanismo de guinada que inverta o sentido do movimento horizontal.

Por isso `x` representa aqui a distância percorrida ao longo da trajetória desde o loiter, e não uma coordenada cartesiana com sinal fixa no referencial de terra. A excursão ida e volta é modelada como uma trajetória em que `x` cresce de zero, na partida, até `r`, na observação, a meio da fase, e continua a crescer até `2r`, no regresso ao loiter, no final da fase. A guinada de cento e oitenta graus que na realidade leva a aeronave de volta na direção do loiter, depois de observar o alvo, não entra nestas equações de plano vertical, e assume-se instantânea e sem custo energético relevante nesta formulação, tal como é usual em problemas de alcance ida e volta na literatura de otimização de trajetória.

A distância física ao loiter, para efeitos de traçado e leitura da solução, obtém-se por reflexão em torno do ponto de observação:

```
distancia_ao_loiter(t) = r - |x(t) - r|
```

É esta grandeza refletida que `src/run.py` usa no gráfico de trajetória.

## Condição de observação, restrição de ponto interior

A condição de observação exige que, nalgum instante interior da excursão, `x` seja igual a `r` e `h` seja no máximo `h_obs`.

O Dymos não suporta nativamente uma restrição de fronteira num instante interior livre, dentro de uma única fase, a sua API de restrição de fronteira, `add_boundary_constraint`, aceita apenas `loc` igual a `initial` ou `final`.

A alternativa mais geral e correta para o caso assimétrico é dividir a excursão em duas fases Dymos dentro da mesma `Trajectory`, uma de ida e outra de regresso, ligadas por uma restrição de continuidade no ponto de encontro, e aplicar aí uma restrição de fronteira genuína, `x` igual a `r` e `h` menor ou igual a `h_obs`, na fronteira final da fase de ida ou inicial da fase de regresso. Essa é a estrutura multi-fase a usar se a simetria deixar de valer; a Fase um não a usa.

A Fase um usa uma única fase Dymos. A condição de observação é imposta diretamente sobre a saída de timeseries no nó da malha de colocação mais próximo do meio da duração da fase, `tau` igual a zero em tempo normalizado. Como as condições de fronteira desta excursão são simétricas, a aeronave parte e regressa ao mesmo estado de loiter, é razoável esperar que o ponto de observação caia perto do meio da duração ótima. Esta é uma simplificação de modelagem, válida para esta formulação simétrica ida e volta, e deixa de ser apropriada se a dinâmica deixar de ser simétrica, por exemplo com vento persistente ou com perfis de subida e descida muito diferentes, caso em que a alternativa multi-fase acima é a que deve ser usada.

Para que exista um nó exatamente no meio normalizado da fase é preciso que o número de segmentos de colocação seja par, condição verificada em `build_phase1_problem`.

A restrição em si é imposta diretamente no `Problem`, `prob.model.add_constraint(...)`, sobre a saída `timeseries.x` e `timeseries.h` no índice do nó de meio de fase, em vez de usar a API de restrição de trajeto ou de fronteira do Dymos, que não cobre este caso.

## Critério de validação

O critério de validação da Fase um, verificado em `tests/test_phase1.py`, é que o problema converge com o `ScipyOptimizeDriver`, SLSQP, que as condições de fronteira e a condição de observação são respeitadas, e que a re-subida depois da observação, do ponto mais baixo até ao loiter, é o termo de custo dominante. Fisicamente é o esperado: subir custa energia potencial que a descida não devolve na mesma medida, por causa do arrasto. A solução ótima tende a planar na descida, com potência próxima de zero, e a usar a maior parte da potência disponível na subida de regresso.
