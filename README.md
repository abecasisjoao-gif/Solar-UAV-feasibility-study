# uav-trajectory

[Versão em português](README.pt.md)

A feasibility study of a persistent-flight solar UAV for wildfire surveillance in mainland Portugal, with the trajectory optimization engine behind it. The question it tries to answer is "how many drones, in how many zones, guarantee a response in under T minutes, given an excursion radius r?". The engine uses Dymos and OpenMDAO and works with any aircraft: every aircraft, scenario and risk parameter lives in a YAML file, and you choose the platform, scenario and phase on the command line.

The full write-up is in [`relatorio/report.pdf`](relatorio/report.pdf) (Portuguese: [`relatorio/relatorio.pdf`](relatorio/relatorio.pdf)), and [`docs/sintese_viabilidade.md`](docs/sintese_viabilidade.md) gives a one-page summary.

## Headline result

In still air and clear sky, a 20-minute response over 95 % of the area burned in 2011-2024 (ICNF data) takes 54 zones and 162 AtlantikSolar drones, and night operation closes with only about 15 % energy headroom. A 6 m/s headwind raises the fleet to 384 drones, and a clearness index of 0.8 removes night operation. The LEEUAV cannot fly through the night at all. Asymmetric banking toward the sun and closed-loop guidance both gave null results.

Please read these numbers as a sizing exercise under stated assumptions, not as a design anyone should deploy. The model has no detection, concurrent alerts, terrain, regulation, cost or flight-data validation, and the report lists everything it leaves out (section 8.2).

## Quick start

```bash
conda env create -f environment.yml
conda activate uav-trajectory
python data/build_risco_pontos.py   # downloads the ICNF burned-area data, needs network
python -m src.sim.coverage --aircraft atlantiksolar --scenario excursao_base --risk portugal_icnf_areaardida
python -m src.sim.sensitivity       # one-at-a-time assumption changes, including headwind
pytest tests/                       # about half an hour with IPOPT installed
```

Phase three and its tests need IPOPT through `pyoptsparse`; without it they are skipped. See [Environment](#environment) for the details and [Running the phases](#running-the-phases) for the other commands. Exact package versions are in `requirements-lock.txt`.

The ICNF portal data may change after the access date (5 September 2026), so a fresh download may not reproduce the numbers exactly. The data comes from ICNF and any use of it should credit them.

## How to cite

See [`CITATION.cff`](CITATION.cff). Code comments, YAML source notes and the files in `docs/` are in Portuguese.

## Fidelity ladder

- Phase zero: validates the solar model before trusting it. Horizontal panel, no excursion. It compares against unambiguous reference quantities (peak irradiance, daily irradiation and cruise power) under Parada's reference condition. It does not compare against the storage-limited maximum endurance, whose definition is hard to replicate (see the note below).
- Phase one: vertical-plane excursion from a surveillance loiter.
- Phase two: loiter with solar balance and a horizontal panel. The formulation, including why the loiter height is fixed, is in the note on level flight and the unsaturated objective below.
- Phase three: three-dimensional loiter with asymmetric banking toward the sun, the central optimization of the study. It converges with IPOPT on both the synthetic file and the real AtlantikSolar. The orbit has a free shape and is confined to a surveillance zone.

All four phases are implemented. The full mathematical formulation of Phase one is in [`docs/formulacao_excursao.md`](docs/formulacao_excursao.md).

Beyond the ladder, the engine has tools that reuse the same physics: a forward-integration simulation of the excursion with its own visualizer, a mass-coupled battery model used in a sizing study, and the response time, coverage and guidance blocks.

### Solar model, clear sky against real sky

The solar model, in `src/physics/solar.py`, follows the r.sun clear-sky model as Parada reimplemented it in chapter 5 of the 2016 thesis. It computes solar position, declination and altitude, extraterrestrial irradiance, direct beam and diffuse component, from the date, local solar time and location of the scenario. A climatological clearness index, `kc`, enters as a constant mean derating. It defaults to `1`, clear sky.

Clear sky systematically overestimates the available energy. Phase zero therefore always uses `kc` equal to one, which is reproducible and comparable with the reference values. Phase two runs twice: once in clear sky, the optimistic bound, and once with an illustrative climatological `kc`, the defensible number. Its `resumo.json` reports both side by side.

The panel normal enters the solar model as a vector, vertical by default (horizontal panel), which is the case in Phases zero and two. The sun vector (east, north, up) comes from solar elevation and azimuth through `sun_vector_earth_frame`. In Phase three, `PanelNormalComp` tilts the normal with bank angle and heading through `panel_normal_vector`. At zero bank it reduces exactly to the vertical case, which `tests/test_solar.py` checks. The tilted diffuse component uses the isotropic sky view factor: horizontal diffuse times (1 + cos of the tilt) / 2, in `clear_sky_diffuse_tilted`.

### Battery capacity limit

`LoiterODE`, in `src/ode/loiter_ode.py`, limits battery charge to the capacity given by `battery.capacity_energy` in the aircraft YAML. Discharge is never limited. Charging tapers off smoothly as the energy approaches capacity, through a charge acceptance factor between one and zero (a cubic smoothstep with a continuous derivative), so the derivatives used by the optimizer survive.

Without this limit the battery would charge past full at midday and bank the whole day's solar surplus. That is physically impossible and would inflate the Phase zero endurance: about 14.3 hours without the limit against about 10.9 with it, at the March equinox. Parada's thesis models this limit explicitly.

### Exact level flight and an unsaturated objective (Phase two)

Phase two rests on three design choices: level flight by construction, an objective that does not saturate, and a fixed loiter height.

Level flight by construction. In level flight `CL` is set by the speed: twice the weight divided by rho times `v` squared times the wing area. Treating `v` and `CL` as independent controls tied by a `load_factor` constraint in a narrow band around one would leave two controls bound by a near-equality at every node, with a nearly singular constraint matrix that SLSQP cannot solve. `LevelFlightCLComp` therefore computes the equilibrium `CL` from `v`, lift equals weight exactly, and no load factor constraint is needed. `v` is the only flight control. The `CL` envelope is a path constraint between `cl_min` and `cl_max`.

Unsaturated objective. Maximizing the final battery energy in clear sky would give an objective pinned at the ceiling, flat, with no descent direction. `src/phases/phase2_loiter_solar.py` therefore carries two energy states. `E` is the real battery energy, with the capacity ceiling, used only in the minimum reserve constraint. `E_margin` is the accumulated net energy margin, with rate `P_net` and no charge limit. The objective maximizes the final `E_margin`. `resumo.json` reports both, and the difference shows how much solar energy is lost because the battery cannot store it.

Fixed loiter height. With a horizontal panel, available solar power and required flight power both grow smoothly with altitude. The trade-off always favours climbing, so an optimized height would always sit at the envelope ceiling. That carries no new information and, with a nearly flat objective around minimum power, keeps SLSQP from converging. The height is therefore a scenario parameter, `loiter.altitude_h_loiter`, an operational choice within permitted airspace. To study the altitude trade-off, run Phase two with several fixed heights and compare the daily energy margins. That outer sweep is not implemented (see the header note of `src/phases/phase2_loiter_solar.py`).

Which aircraft validates convergence. The LEEUAV battery, about 93 W·h, is far too small for continuous night flight. Phase zero shows an endurance of only about 10.9 hours from a dawn takeoff, so it is not persistent flight. The Phase two reserve constraint is infeasible for the LEEUAV over a 24-hour loiter, by a wide margin, and no reformulation fixes a real physical deficit. The convergence test in `tests/test_phase2.py` therefore uses the AtlantikSolar, with its 720 W·h battery, and checks exit mode 0 in clear and real sky.

### Phase three: asymmetric banking, one turn of fixed duration

Phase three extends Phase two with a separate `Loiter3DODE`, in `src/ode/loiter_ode_3d.py`, adding horizontal kinematics (position `x`, `y` and heading `psi`) and the bank angle `phi` as a control. In a coordinated turn the load factor is `n = 1 / cos(phi)`. `BankedFlightCLComp` generalizes `LevelFlightCLComp` by multiplying the level-flight `CL` by `n`, so induced drag in `CD = CD0 + k CL²` rises with the square of the load factor. That is the propulsive cost of banking. `PanelNormalComp` tilts the panel normal with `phi` and `psi`, and `SolarPowerComp` is unchanged.

Phase three optimizes a single closed loiter turn at a fixed sun position, chosen by the caller through `t_solar_hours`. A turn lasts seconds to a few minutes, far less than the sun needs to move appreciably. Optimizing the whole day, with the bank profile varying with the sun, is out of scope (see Limitations).

The turn duration is fixed. With a free duration the optimizer would have a shortcut unrelated to asymmetric banking: stretching the whole turn and banking even less than the reference always increases the net energy of a longer, slower turn. The duration is the nominal period `2 pi R / v_loiter`, with `R` from the dedicated scenario field `loiter.radius_r_loiter`. The only remaining freedom is the shape of the `phi` and `v` profiles over the turn.

The comparison reference is tied to the same fixed duration. The banking gain is measured against a turn with constant `phi` and `v`, banked at the minimum that closes the orbit in that duration, `tan(phi) = 2 pi v / (g T)`. The reference speed is chosen by a scalar search inside the envelope to maximize the net energy of that turn. A fixed-radius reference would obey a different `phi`-`v` relation from the optimized orbit, and the optimizer could exploit a cheaper combination through that extra freedom alone, reporting a nearly identical "gain" at low and high sun. The reference radius is tight, `100 m` in the illustrative scenarios, which leaves the reference bank at a few degrees with room above and below.

The objective keeps a single energy state `E`. Over one turn the energy change is small compared with capacity, so `E` starts at mid capacity, away from both the reserve and the charge ceiling.

### Phase three: free-form orbit inside a surveillance zone

The orbit shape is free so that the banking can adapt to the sun. With a start point fixed at the origin and the same symmetric circle as both initial guess and reference, the optimizer would stay near that trivial solution and hide any benefit.

`x` and `y` are tied to no radius. Besides orbit closure, the only geometric constraint is a zone path constraint (`ZoneDistanceComp`): the squared distance `x² + y²` stays below `loiter.radius_r_loiter` squared. The optimizer can tighten the arc facing the sun and widen the return arc.

Closure is a periodic linkage from the phase to itself (`traj.link_phases`), with final `x`, `y` equal to initial. `x(0) = y(0) = 0` is not imposed. Fixing the start at the zone centre would force the whole orbit diameter inside the radius, almost twice as restrictive as intended, and led to severe IPOPT infeasibility near the exact zone radius.

Sign convention of `panel_normal_vector`. In a coordinated turn the horizontal lift component points to the centre of the turn, so the panel normal tilts toward the inside of the turn. Direct integration of the kinematics confirms it. By symmetry in `psi` the convention leaves the achievable gain unchanged and only decides which side the reported orbit tightens.

Bank envelope. `phi` lies between zero and `phi_max = arccos(1 / n_max)`, from `flight_envelope.load_factor_max_n`. For `n_max` = 2 that is about 60°. Speed is free between `v_min` and `v_max`. In practice it is the `CL` envelope that limits the useful bank at a given speed, ahead of the structural load factor.

Initial guess. `set_initial_guess` starts exactly from the reference turn solved on the same mesh by `solve_reference_on_mesh`, a point that is feasible by construction. Seeding an arbitrary asymmetric profile can lead IPOPT to a genuine local optimum worse than the reference.

Driver. `pyOptSparseDriver` with IPOPT by default (`build_driver` in `src/run.py`, `--driver scipy` to override). The zone constraint stays active over a whole arc of the optimal orbit, which SLSQP cannot solve. `hessian_approximation` is `limited-memory` because OpenMDAO only provides first derivatives, and `acceptable_tol` / `acceptable_iter` let IPOPT accept a practical point instead of polishing numerical noise for thousands of iterations. The gain is a small fraction of the turn energy, so this phase uses a tighter tolerance (`1e-11` with SLSQP, `1e-6` with IPOPT).

### Phase zero validation targets

Parada's published maximum endurance, 7.5 hours at the March equinox and about 10 in September (thesis table 5.4), is a storage-limited endurance whose definition is hard to replicate. Phase zero validates instead against unambiguous clear-sky quantities, under Parada's reference condition (Pampilhosa da Serra, 1300 m, Linke turbidity 3, clear sky):

- Peak global horizontal irradiance at solar noon: about 850 to 855 W/m² at the March equinox, about 990 W/m² in August.
- Daily irradiation: about 6.1 to 6.2 kWh/m²/day at the March equinox, about 8.0 kWh/m²/day in August.
- Cruise power, matched by fitting the LEEUAV `C_D0`: about 61.5 W at 7.53 m/s.

`resumo.json` compares the first two with the scenario's `validation_reference` values. The simulated endurance is informative only: it is the maximum airtime from a dawn takeoff, a different definition from Parada's.

## Forward-integration excursion simulation

A second simulation solves the Phase one state equations by forward integration (`scipy.integrate.solve_ivp`), with controls that are prescribed in advance, without optimization. States and dynamics are exactly those of Phase one. It answers what a given control profile does and does not search for the best one. It lives in `src/sim/excursion_forward.py`; the right-hand side, `excursion_rhs`, is pure Python with the same aerodynamics and propulsion formulas, which avoids assembling an OpenMDAO component graph at every integrator evaluation.

### Default control profile

`default_control_profile` prescribes controls against distance travelled `x`, which ties it to the geometric milestones of the Phase one excursion (see the note on `x` in `docs/formulacao_excursao.md`):

- level outbound cruise;
- power-off glide down to the observation point at `x` = `r`;
- high-power climb back between `x` = `r` and `2r`, until the loiter height is recovered.

It then levels off for the remaining distance, which avoids badly overshooting the loiter height without feedback. The return climb dominates the energy cost.

### Consistency check against Phase one

`simulate_from_phase1_solution` integrates forward with the controls Phase one optimized. `phase1_control_profile` rebuilds `CL(t)` and `P(t)` with one polynomial per Radau segment, because each segment represents the control with its own polynomial and there are genuine discontinuities between segments.

Total energy matches within 1e-6 relative, and the trajectory up to the second to last unique node matches within a loose tolerance (`tests/test_excursion_forward.py`). The last node is excluded: with `fix_final=True`, the Radau transcription extrapolates the final value from interior collocation nodes and no differential equation enforces it locally, so it can correspond to an abrupt final manoeuvre that open-loop integration does not reproduce. `T`, `D` and `L` recomputed in pure Python match the Phase one timeseries node by node.

### Visualizer

`src/sim/visualize_excursion.py` draws a multi-panel figure: height against distance to the loiter, plus speed, flight path angle, battery energy and electrical power against time. `animate_excursion` optionally saves a GIF through matplotlib's Pillow writer, without ffmpeg.

### Running it

```bash
python -m src.sim.excursion_forward --aircraft atlantiksolar --scenario excursao_base
python -m src.sim.excursion_forward --aircraft atlantiksolar --scenario excursao_base --reproduce-phase1
```

Output goes to `results/<aircraft>_<scenario>_excursao_forward/` or `..._excursao_forward_phase1/`: `timeseries_forward.csv`, `trajetoria_forward.png` and `resumo_forward.json`.

## Mass-coupled battery and sizing study

### Mass-energy coupling

A bigger battery is heavier. Without this coupling more capacity would be free energy and no sizing optimum would exist. It is in `src/physics/battery.py`:

```
battery_mass   = energy / energy_density
new_total_mass = (total_mass - battery_mass) + new_battery_mass
```

Energy density comes from `battery.energy_density_wh_per_kg`: 251 W·h/kg for the AtlantikSolar (Panasonic NCR18650b nominal specification) and 132.8 W·h/kg for the LEEUAV (capacity divided by battery mass, both from Parada). Total mass then changes aerodynamics and consumption through the level-flight `CL` and induced drag.

### Sizing study

`src/sim/battery_sizing.py` sweeps battery size and computes for each:

- the energy of one excursion, by forward integration with the default profile;
- the persistence margin: the minimum battery energy over 24 hours from solar noon with a full battery, minus the reserve;
- the night excursion capacity: how many excursions the margin covers, zero if the margin is negative.

Too small a battery does not last the night. Too large a battery weighs more, induced drag rises roughly quadratically, and past some point the extra consumption exceeds what the day's sun can cover.

That trade-off alone is misleading, because mass can grow without bound. Without a feasibility limit the optimum would be about 4020 W·h, a 16.0 kg battery in a 6.93 kg aircraft. The sweep applies two constraints:

- Structural, the one that binds. Total mass cannot exceed `mass.max_takeoff_mass`. For the AtlantikSolar it is 7.5 kg, the lower end of the 7.5 to 8 kg that follows from the 6.93 kg design mass plus maximum payload (an accepted estimate). For the LEEUAV it is 6.49 kg, the same proportional margin on Parada's design mass.
- Lift-off, a secondary check. `v_lof = sqrt(2 m g / (rho S C_Lmax))` must not exceed `v_max`. On its own it is permissive: even at 20 kg the AtlantikSolar stays well below 20.8 m/s.

An infeasible size is excluded from the search. The result says whether the optimum is interior or at a corner against the mass limit.

For the AtlantikSolar in `loiter_verao`, 40 sizes between 0.15 and 1.5 times the original capacity give a best feasible size of 831 W·h, total mass 7.32 kg out of 7.5 kg, with 8 night excursions. It is the smallest size that reaches the maximum count; 856 W·h gives the same 8 excursions, and the sweep is infeasible by mass from 881 W·h.

### Running it

```bash
python -m src.sim.battery_sizing --aircraft atlantiksolar --scenario loiter_verao \
       --num-points 40 --min-factor 0.15 --max-factor 1.5
```

The default range, 0.15 to 8 times the original capacity, is deliberately wide and gives little resolution near the mass limit, hence the flags above. Output goes to `results/<aircraft>_<scenario>_dimensionamento_bateria/`: `varrimento_bateria.csv` (one row per size, with feasibility), `dimensionamento_bateria.png` and `resumo_dimensionamento.json`.

## Response time (block D)

The study fills in one sentence: "N drones in M zones guarantee a response in under T minutes, given an excursion radius r". Block D, in `src/sim/response_time.py`, handles T and how it depends on r and the time of day. For a drone loitering at a zone centre and alerted to a target at ground distance `r`:

```
T(r) = t_command + t_transit(r)
```

- `t_command`, radio latency from alert to acknowledged order: `response.command_latency_s`, a constant estimate of 30 s for a beyond-line-of-sight relayed link. There is no range-dependent term.
- `t_transit(r)`, flight time from the loiter to overhead the target, by forward integration with `dash_control_profile`. The outbound leg is level at loiter height at a dash speed of `response.dash_speed_fraction` times `v_max`; the return is at loiter speed. Observation counts at loiter height: the descent to confirm the fire is a later step. This differs from the default excursion profile, which measures a routine surveillance excursion.

### The trade-off

Flying faster shortens `T` but costs more energy per excursion, which cuts the number of excursions possible at night. By day the solar balance covers it. The module sweeps dash speed and reports `T(r)`, excursion energy and night excursion capacity (the floor of persistence margin over excursion energy). The margin does not depend on dash speed and is computed once.

A solar aircraft has little spare propulsion. The AtlantikSolar has `power_max` of only 150 W against 45 W cruise, so level flight is sustainable only up to about 16.5 m/s. Above that, dash power saturates (flagged in `dash_power_saturated`). For `excursao_base` with `r` = 10 km:

- at loiter speed, no dash: `T` = 19.0 min, 83 kJ per excursion, 3 night excursions from a 280 kJ margin;
- at nominal dash (16.2 m/s reached on arrival because of power saturation): `T` = 10.6 min, 133 kJ per excursion, 2 night excursions.

### Running it

```bash
python -m src.sim.response_time --aircraft atlantiksolar --scenario excursao_base
```

Output goes to `results/<aircraft>_<scenario>_tempo_resposta/`: `tempo_resposta_vs_velocidade.csv`, `tempo_resposta_vs_raio.csv`, `tempo_resposta.png` and `resumo_resposta.json`.

## National coverage (block C)

Block C, in `src/sim/coverage.py`, closes the headline sentence by combining `T(r)` with a wildfire risk map of mainland Portugal:

1. `r` from the response budget. `radius_from_response_budget` inverts the monotonic `T(r)` for the largest `r` meeting `target_response_time_min`.
2. Risk field. A latitude-longitude grid normalized to [0, 1], of one of two types:
   - `parametric` (`config/risco/portugal_parametrico.yaml`): background value plus Gaussian hotspots, roughly following the historical regional ranking of burned area. It is an illustrative map with no official status.
   - `pointfile` (`config/risco/portugal_icnf_areaardida.yaml`): the real data path. `data/build_risco_pontos.py` downloads ICNF's national burned area cartography (public ArcGIS REST portal, 2011-2024), takes each polygon's centroid and aggregates burned hectares on a 0.05° grid into `data/risco_pontos.csv`, with provenance in `data/risco_pontos_fonte.md`. Neither file is versioned. Regenerate with `python data/build_risco_pontos.py` (network needed) or `--from-raw` from the local cache.
3. Zone placement. `greedy_weighted_cover` repeatedly places the station covering the most uncovered demand until `covered_risk_target`. The denominator is all demand: raw burned hectares for `pointfile` (stations within `station_max_distance_km` of a point), or all cells for `parametric` (where `risk_threshold` only restricts station positions). `M` is the number of zones.
4. Number of drones, with night load sharing. Block D's night capacity is per drone, and `k` drones on station in a zone sustain `k` times as many excursions. Each station is sized as `max(operational baseline, ceil(expected_night / capacity_per_drone))`, plus `drones_per_zone_reserve`, giving `N = M × (on_station + reserve)`. If capacity per drone is zero, no fleet size solves it: the summary sets `night_operations_infeasible_at_r` and the fleet covers daytime only.

The risk file does not follow the `value / units / source` schema; `_validate_risk_config` validates it by hand. For real data, the covered fraction is the share of all burned hectares within `r` of a station. The `pointfile_sigma_km` smoothing only affects the plotted map.

For the AtlantikSolar, `r` = 19.3 km and 95 % coverage needs M = 54 zones and N = 162 drones (2 on station plus 1 reserve). For 50, 80 and 90 %: M = 11, 27, 39 and N = 33, 81, 117. The LEEUAV needs M = 48 and N = 96, daytime only. The parametric field includes sea and Spain and gives no national figure.

Sensitivity to assumptions, including headwind, runs with `python -m src.sim.sensitivity`.

### Running it

```bash
python data/build_risco_pontos.py    # once, needs network
python -m src.sim.coverage --aircraft atlantiksolar --scenario excursao_base --risk portugal_icnf_areaardida
python -m src.sim.coverage --aircraft atlantiksolar --scenario excursao_base --risk portugal_parametrico
```

Output goes to `results/<aircraft>_<scenario>_<risk>_cobertura/`: `zonas.csv`, `mapa_cobertura.png` and `resumo_cobertura.json`.

## Energy-aware closed-loop guidance (block B)

Block B, in `src/sim/guidance_policy.py`, is a feedback law that picks loiter speed from the energy state, whereas Phase two solves offline for a day known in advance. It integrates forward in pure Python over the same energy balance and clear-sky model as `LoiterODE`.

Observed at each step: battery energy `E(t)`, solar time `t`, and the solar forecast to the end of the window, optionally with a forecast `kc` different from the real one.

Control law. A backward pass gives the required energy `E_req(t)`: the minimum the battery must hold at `t` so that, flying at minimum-power speed `v_mp` under the forecast, it stays above the reserve `E_res` to the end of the window. With margin `m(t) = E(t) − E_req(t)`:

- `m < m_low`: saving mode, fly at `v_mp` and inhibit discretionary excursions (urgent fire excursions are never inhibited);
- otherwise: nominal mode, fly at `v_loiter`;
- hysteresis: return to nominal only when `m` is comfortably above `m_low`.

The law never exceeds `v_loiter`, so it cannot turn surplus from saturated hours into extra speed or range. When the battery is full, flying at mission speed is right: the extra consumption over `v_mp` is covered by sun that would be wasted. Battery energy enters only as a constraint (`E ≥ E_req`).

Comparison. Against two plans under the same real `kc`: fixed `v_loiter` (the naive plan) and the best constant speed chosen on the forecast.

### Result

| Case | Minimum margin over reserve |
|---|---|
| Nominal, AtlantikSolar, `loiter_verao` | policy and naive plan 129 W·h; best constant speed 210 W·h |
| Severe error, `equinocio_marco`, `kc` 1.0 → 0.21 | policy +1.8, naive +0.7, best constant +8.4 W·h: all stay above the reserve, by little (at real `kc` 0.18 they turn negative: policy −26, naive −28 W·h) |
| LEEUAV, `loiter_verao` | policy −544, naive −952 W·h |

This is a null result: the policy gains about 1 W·h over the naive plan and does not beat the best constant speed. On the LEEUAV it cuts the deficit from 952 to 544 W·h (about 408 W·h), but no plan lasts through the night.

### Running it

```bash
python -m src.sim.guidance_policy --aircraft atlantiksolar --scenario loiter_verao
python -m src.sim.guidance_policy --aircraft atlantiksolar --scenario equinocio_marco --forecast-kc 1.0 --actual-kc 0.21
```

Output goes to `results/<aircraft>_<scenario>_guiamento/`: one `serie_*.csv` per policy, `guiamento.png` and `resumo_guiamento.json`.

## Environment

The project uses Python 3.11. Conda is recommended: it resolves the scientific dependencies of Dymos and OpenMDAO better than plain pip, and the optional pyOptSparse with IPOPT driver comes from conda-forge.

```bash
conda env create -f environment.yml
conda activate uav-trajectory
```

Without conda:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Dymos and OpenMDAO are listed in `requirements.txt`. The project was validated with OpenMDAO 3.44 and Dymos 1.15 on Python 3.11. Exact versions are in `requirements-lock.txt`.

### Optional driver: pyOptSparse with IPOPT

The default driver is `ScipyOptimizeDriver` with SLSQP, used in every optimizing phase except Phase three, which needs IPOPT (Phase zero only integrates and uses no driver):

```bash
conda install -c conda-forge pyoptsparse cyipopt
```

The driver is chosen in one place, `build_driver` in `src/run.py`. `--driver scipy` forces SLSQP, which is not expected to converge on the free-form orbit. `--driver pyoptsparse` uses IPOPT in the other phases.

Windows note: with some conda-forge numpy/MKL installs, `numpy.linalg.svd` crashes the process, taking down OpenMDAO's automatic scaling report and any LAPACK-based driver. Every `om.Problem()` call here passes `reports=False`. If SVD still crashes on a trivial matrix, switch to OpenBLAS: `conda install -c conda-forge "libblas=*=*openblas" "liblapack=*=*openblas"`.

## Running the phases

```bash
python -m src.run --aircraft leeuav --scenario validacao_parada --phase 0
python -m src.run --aircraft atlantiksolar --scenario excursao_base --phase 1
python -m src.run --aircraft leeuav --scenario excursao_base --phase 1 --driver pyoptsparse
python -m src.run --aircraft atlantiksolar --scenario loiter_verao --phase 2
python -m src.run --aircraft atlantiksolar --scenario loiter_verao --phase 3
```

- `--aircraft`: `leeuav`, `atlantiksolar`, or the path to your own aircraft YAML.
- `--scenario`: a file name in `config/scenario` without extension, or a path. Phase zero uses `validacao_parada`, Parada's exact reference condition; `equinocio_marco` and `equinocio_setembro` are illustrative, at an approximate location. Phase three uses `loiter_verao`, the only scenario with `loiter.radius_r_loiter`.
- `--phase`: `0`, `1`, `2` or `3`.
- `--driver`: `scipy` (SLSQP, default) or `pyoptsparse` (IPOPT, default in Phase three). Not used by Phase zero.
- `--num-segments`, `--transcription-order`: Radau transcription parameters. `num-segments` must be even.
- `--skip-pair-validation`: skips the check that `leeuav.yaml` and `atlantiksolar.yaml` are structurally identical, useful with incomplete aircraft files.

Fields consumed by a phase are never `null`. If one is missing, `require_value` fails early with a clear message.

### Phase zero outputs

Phase zero optimizes nothing. It integrates battery energy over 24 hours with a horizontal panel, clear sky and fixed cruise speed, and searches discretely for the best takeoff time. It takes ten to twenty seconds. Output in `results/<aircraft>_<scenario>_fase0/`: `perfil_diario.csv`, `irradiancia_e_energia.png` and `resumo.json` (irradiance and irradiation against reference, cruise power and speed, and the informative endurance with takeoff time).

### Phase one outputs

`results/<aircraft>_<scenario>_fase1/`: `timeseries.csv`, `trajetoria_e_potencia.png` and `resumo.json` (total energy consumed and run data).

### Phase two outputs

Runs automatically in clear sky and with an illustrative real `kc`. Output in `results/<aircraft>_<scenario>_fase2/`:

- `timeseries_ceu_limpo.csv`: states and controls, including both `E` and `E_margin`;
- `energia_e_controlos.png`: real battery energy and uncapped margin in clear sky, real energy in real sky, and optimized controls;
- `resumo.json`: for both skies, initial and final energy, gross daily margin, favourable balance flag, minimum battery energy, headroom over reserve, persistence feasibility, energy lost to saturation and loiter height. Final minus initial energy is not a persistence indicator: it is always zero or negative because the battery starts full.

### Phase three outputs and result

Phase three optimizes the free-form orbit at low sun (20° elevation) and high sun (60°), converted to local solar time by `solar.time_for_target_elevation`. The hypothesis is a larger banking gain at low sun, since at high sun the panel is already well oriented. Output in `results/<aircraft>_<scenario>_fase3/`: `timeseries_sol_baixo.csv`, `timeseries_sol_alto.csv`, `pranchamento_e_energia.png` and `resumo.json` with a `mesh_convergence` block.

#### Comparison method

- Same footing. `solve_reference_on_mesh` solves the reference turn as a feasibility problem on the same Radau mesh as the optimized orbit. Comparing a coarse collocation orbit with the fine trapezoidal integration of `reference_loiter_result` would let discretization error decide the sign of the "gain"; that analytic value is only recorded, as `net_energy_j_analytic`. The reference speed search is capped at `min(v_max, loiter.speed_v_loiter)` and respects the `CL` envelope, so the reference stays admissible.
- Sanity check. The optimizer starts from the reference, and `assert_optimized_not_worse_than_reference` (called from `bank_gain_j`) verifies the optimized net energy is not below it beyond a small tolerance. This is needed because IPOPT can report `Solve Succeeded` on a local optimum worse than the reference. `_run_phase3_optimization` treats that as an invalid gain on that mesh.
- Mesh convergence. `_run_phase3_mesh_convergence` runs 10, 16 and 24 segments, retrying a failed mesh from the previous converged solution. A gain counts as physical only if it stabilizes between the two finest converged meshes with the same sign and exceeds a noise floor of 0.1 % of the reference energy.

#### Result, AtlantikSolar, `loiter_verao`, IPOPT

| Segments | Low sun driver | Low sun valid | Low sun gain | High sun driver | High sun valid | High sun gain |
|---|---|---|---|---|---|---|
| 10 | Solve Succeeded | yes | +31.65 J (+1.27%) | Solve Succeeded | yes | +0.16 J (+0.0013%) |
| 16 | Solve Succeeded | no, worse than reference | n/a | Solve Succeeded | yes | +0.07 J (+0.0006%) |
| 24 | Infeasible (IPOPT) | no | n/a | Infeasible (IPOPT) | no | n/a |

Low sun: fewer than two meshes converge, so the gain cannot be shown to stabilize. It is +1.27 % at 10 segments, invalid at 16, and the 24-segment problem is infeasible. With the earlier power chain the 24-segment solve converged and the gain fell to +0.0059 %, inside the noise floor, so we read the coarse-mesh value as a discretization effect and report no banking gain.

High sun: the gain is +0.0013 % at 10 segments and +0.0006 % at 16, two orders of magnitude below the 0.1 % floor, and the 24-segment problem is infeasible. The gain does not stabilize between meshes and sits inside the noise.

In this formulation the benefit of asymmetric banking cannot be distinguished from zero at either sun position. The likely reason is induced drag, which rises with the square of the load factor and cancels the solar gain of reorienting the panel, even with a free orbit and bank up to about 60°.

## Tests

```bash
pytest tests/
```

In dependency order:

1. `test_params.py`: both aircraft files are structurally identical and valid; the validator fails early on missing fields or inconsistent units.
2. `test_aero.py`: lift, drag and load factor at known points; derivatives by complex step.
3. `test_solar.py`: declination, noon altitude, plausible clear-sky irradiance, zero power at night, derivatives. Peak irradiance and daily irradiation within 5 % of independently checked values at the March equinox (same order of magnitude in August). Sun vector, azimuth, panel normal, tilted diffuse and `time_for_target_elevation`.
4. `test_loiter_ode.py`: exact level flight, energy balance and derivatives, battery capacity limit and the uncapped `P_net` output.
5. `test_loiter_ode_3d.py`: `BankedFlightCLComp` reduces to level flight at zero bank, load factor is 1/cos(phi), coordinated turn kinematics and the full `Loiter3DODE`.
6. `test_phase1.py`: Phase one converges with SLSQP and meets boundary and observation conditions; the return climb dominates the cost.
7. `test_phase0.py`: reference irradiance and irradiation within 5 % in `validacao_parada`. Slower, since it integrates several takeoff times.
8. `test_phase2.py`: convergence on the synthetic file within the envelope; real `kc` never gives more energy than clear sky; AtlantikSolar in `loiter_verao` exits with mode 0 in both skies.
9. `test_phase3.py`: convergence with IPOPT on the synthetic file, orbit closure, bounds, a larger gain at low sun than at high sun, the sanity check, the mesh convergence mechanism and the real AtlantikSolar case. The whole module is skipped through `pytest.importorskip("pyoptsparse")` when the optional package is not installed.
10. `test_excursion_forward.py`: plausible default profile; forward integration matches the Phase one solution.
11. `test_visualize_excursion.py`: smoke test of the figure and animation.
12. `test_battery.py`: mass-energy coupling.
13. `test_battery_sizing.py`: no feasible size exceeds the takeoff mass limit; the lift-off condition rejects stall speeds above `v_max`; the constrained optimum lands near the real 720 W·h battery and far from the unconstrained 3960 W·h.
14. `test_response_time.py`: `response` blocks and units, transit time strictly increasing with `r`, dash at loiter speed reduces to level flight, faster dash never increases response time or night capacity.
15. `test_coverage.py`: haversine, parametric and `pointfile` fields, greedy cover reaching its target, night load sharing, the infeasible-night flag, the radius inversion and the ICNF risk file.
16. `test_guidance_policy.py`: `v_mp`, `E_req`, the null result in nominal and severe-error cases, speed never above `v_loiter`, no rapid mode switching, and the LEEUAV deficit.
17. `test_sensitivity.py`: the headwind radius correction.

Phases one to three are tested with synthetic files in `tests/fixtures/`, with comfortable margins, so convergence does not depend on assumed real-aircraft values. Phase zero tests use the real LEEUAV. The real-aircraft tests of Phases two and three and of battery sizing use the AtlantikSolar, the only platform that sustains a 24-hour solar loiter.

## Parameters of the two platforms

Primary sources: ETH Zurich papers for the AtlantikSolar (Oettershagen et al., "JFR 81h" below) and Parada's 2016 master's thesis for the LEEUAV. Field-by-field citations are in the aircraft YAML files.

Warning: the 61.5 W cruise power belongs to the LEEUAV. The AtlantikSolar reference is 45 W. Swapping them distorts any endurance calculation by about 35 %.

In the YAML `source` field, derived or assumed values are labelled `ESTIMATIVA` (estimate), `ASSUNCAO` (assumption) or `AJUSTADO` (fitted).

### Geometry, mass, aerodynamics

| Field | AtlantikSolar | LEEUAV | Origin |
|---|---|---|---|
| Wingspan | 5.69 m | 5.0 m | JFR 81h / Parada §3.3 |
| Wing area S | 1.735 m² | 1.67 m² | JFR 81h (chord × span) / Parada (167 dm²) |
| Design total mass | 6.93 kg | 6.0 kg | JFR 81h / Parada tab. 3.19 |
| Battery mass | 2.92 kg | 0.702 kg | JFR 81h / Parada tab. 3.19 |
| Maximum takeoff mass | 7.5 kg | 6.49 kg | structural estimate |
| C_D0 | 0.01837 | 0.047 | XFoil MH139-F + JFR eq. 8 parasitic / fitted to 56.3 W cruise propulsion (Parada tab. 5.8) |
| k (induced drag) | 0.0187 | 0.026 | 1/(π·e·λ), from JFR eq. 9 / Parada's λ≈15 |
| C_L min | 0.0 | 0.0 | operational estimate |
| C_L max | 1.17 | 1.6 | equilibrium at stall (JFR) / 3D C_Lmax (Parada) |
| Reference air density | 1.225 kg/m³ | 1.085 kg/m³ | sea level / 1300 m (Parada's test altitude) |

### Propulsion, battery, envelope

| Field | AtlantikSolar | LEEUAV | Origin |
|---|---|---|---|
| Propulsive efficiency η_p | 0.62 | 0.559 | JFR / Parada tab. 4.7 (cruise) |
| Maximum electrical power | 150 W | 410.3 W | estimate for both (LEEUAV: Parada's climb power taken as ceiling) |
| Battery capacity | 720 W·h | 93.24 W·h | JFR 81h / Parada tab. 5.6 |
| Initial energy E_0 | full | full | assumption |
| Reserve E_res | 20 % | 20 % | assumption |
| Battery energy density | 251 W·h/kg | 132.8 W·h/kg | NCR18650b cell / capacity ÷ mass |
| v_min, v_max | 7.4, 20.8 m/s | 6.4, 21.0 m/s | v_min: stall (JFR) / estimate; v_max: estimate |
| γ_min, γ_max | ∓15° | ∓15° | operational estimate |
| n_max | 2.0 | 2.5 | structural estimate |
| h_min, h_max | 100, 3000 m | 100, 2000 m | operational estimate |

### Solar

| Field | AtlantikSolar | LEEUAV | Origin |
|---|---|---|---|
| Panel area | 1.4 m² | 0.80 m² | JFR 81h / Parada §3 |
| Panel peak power | 280 W | 180 W | JFR 81h / estimate (area × 1000 × cell η) |
| Cell efficiency | 23.5 % | 22.6 % | JFR 81h / Parada (SunPower C60) |
| Array areal efficiency | 0.200 | 0.20 | JFR 81h / Parada tab. 5.1 |
| camber | 0.93 | 0.90 | Basílio 2026 (clear-sky years) / Parada tab. 5.1 |
| mppt_tracking | 0.98 | 0.92 | Basílio 2026, conservative energy-budget value / Parada tab. 5.1 |
| temperature_derate | 0.9675 | 1.0 | Basílio 2026 (NOCT 45 °C, energy-weighted) / neutral (already in Parada's areal η) |
| conversion (buck) | 0.97 | 1.0 | Basílio 2026, design estimate (not yet bench-measured) / neutral |
| mismatch_wiring | 0.97 | 1.0 | Basílio 2026 (band 0.94 to 0.99) / neutral (already in Parada's chain) |

### Reference performance (informative)

| Field | AtlantikSolar | LEEUAV | Source |
|---|---|---|---|
| Nominal cruise power | 45 W (40-46) | 61.5 W | JFR 81h / Parada tab. 5.8 |
| Cruise speed | 8.6 m/s (8.3-9.0) | 7.53 m/s | JFR 81h / Parada |
| Overall speed envelope | 30-75 km/h | `null` | JFR 81h |
| Climb power | `null` | 410.3 W | Parada tab. 5.8 |
| Reference test altitude | `null` | 1300 m | Parada |
| Reference endurance | `null` | 7.5 h (March); ~10 h (September) | Parada |

### Limitations and accepted assumptions

Every value in this section is an accepted assumption of the study, and the conclusions are conditional on them. To change one, edit the YAML and rerun.

- Phase three optimizes one turn with the sun fixed, not a whole day.
- The outer sweep over Phase two loiter height is not implemented.
- Radio latency is a constant, with no datalink model.
- The confirmation descent over the fire is not part of the response time.
- The risk map uses ICNF historical burned area only; rural fire hazard maps and DGT's integrated landscape management areas were not cross-checked.
- The guidance policy does not quantify the effect of inhibiting discretionary excursions.

The fields below do not come from the literature and are consumed by a phase or tool.

| Field | Value | Where it enters | Basis | Effect if wrong |
|---|---|---|---|---|
| `mass.max_takeoff_mass` | 7.5 / 6.49 kg | structural constraint in `battery_sizing` | design mass + max payload (ETH); proportional margin (LEEUAV) | moves the battery optimum |
| `propulsion.power_max` (AtlantikSolar) | 150 W | power ceiling, Phases 1-3 and block D dash | estimate (climb ≫ 45 W cruise) | limits dash speed and minimum T |
| `solar.conversion` (AtlantikSolar) | 0.97 | solar chain | design estimate, not yet measured on the bench (Basílio 2026) | scales collected energy roughly linearly |
| `solar.mismatch_wiring` (AtlantikSolar) | 0.97 | solar chain | Basílio 2026, band 0.94 to 0.99 | same |
| `system.constant_load_power` | 5.0 W | constant system load | order of magnitude for small UAV avionics and payload | moves persistence margin and night capacity |
| `response.command_latency_s` | 30 s | fixed term of `T(r)` | relayed beyond-line-of-sight link | constant offset, ~2.5 % of a 20 min target |
| `response.dash_speed_fraction` | 0.9 | nominal dash point | near the envelope without touching it | picks the point on the swept curve |
| Operating envelope | `cl_min=0`, `γ=∓15°`, `n_max`, `h_min/h_max`, `v_max` | box limits, Phases 1-3 | conventional choices | loose in the illustrative cases |
| `battery.initial_energy_e0`, `reserve_energy_e_res` | full, 20 % | energy boundaries | operating convention | shifts reserve headroom |

Fields left `null` (`PROVISORIO`) are consumed by no running phase: `reference_performance.{climb_power_nominal, reference_altitude, endurance_reference_a, endurance_reference_b}` for the AtlantikSolar and `reference_performance.{cruise_power_band_*, cruise_speed_band_*, flight_envelope_speed_*_kmh}` for the LEEUAV. The only consumer is the Phase zero summary (`endurance_reference_a`), run for the LEEUAV only; pointing it at the AtlantikSolar makes `require_value` fail on purpose.

### Scenario fields: solar environment and system

| Field | Description | Illustrative value |
|---|---|---|
| `solar_environment.linke_turbidity_tlk` | Linke turbidity for clear sky in mainland Portugal | 3.0 |
| `solar_environment.clearness_index_kc` | climatological clearness index, 1 = clear sky | 1.0 |
| `system.constant_load_power` | constant avionics and payload load (estimate) | 5.0 W |
| `validation_reference.peak_irradiance_reference` | reference noon global horizontal irradiance, optional | 853.0 W/m² |
| `validation_reference.daily_irradiation_reference` | reference daily irradiation, optional | 6.16 kWh/m² |
| `loiter.radius_r_loiter` | surveillance loiter radius, Phase three only | 100.0 m |

## Repository layout

```
uav-trajectory/
├── config/
│   ├── aircraft/          # one YAML per platform
│   ├── risco/             # wildfire risk fields, parametric and ICNF
│   └── scenario/          # date, location, excursion, loiter
├── data/                  # external data and the ICNF script, see data/README.md
├── src/
│   ├── io/                # YAML loading and validation
│   ├── physics/           # aerodynamics, propulsion, solar, battery
│   ├── phases/            # one module per phase
│   ├── ode/               # differential equation systems
│   ├── sim/               # forward integration, visualizer, battery sizing,
│   │                      # response time, coverage, guidance, sensitivity
│   └── run.py             # command-line entry point
├── tests/                 # tests and synthetic fixtures
├── relatorio/             # reports in English and Portuguese, with figures
├── results/               # run outputs, ignored by git
└── docs/                  # Phase one formulation, feasibility summary, ODE and Jacobian notes (PDF)
```

Runtime artefacts (OpenMDAO and Dymos `*_out` directories, `__pycache__`, `.pytest_cache`) are covered by `.gitignore`.

## Authors and licence

João Abecasis and Rodrigo Basílio. Independent work, not affiliated with or endorsed by any institution. Licence: Apache 2.0.

Author contributions: J.A. conceived the study, developed the trajectory optimization engine and all analyses, and wrote the report. R.B. provided the power-chain loss factors and the real-weather results, from his power-electronics report (R. S. Basílio, *Power Electronics for a Solar-Powered UAV: Design, Control and Closed-Loop Model-Based Validation of a Maximum Power Point Tracking Converter*, independent technical report, 2026, https://github.com/rodrigo-silva-basilio/uav_solar_avionics).

AI assistance: we used Claude (Anthropic) for language review, code checks and organization of the repository. The authors take responsibility for all content.
