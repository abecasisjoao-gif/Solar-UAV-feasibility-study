# uav-trajectory

Feasibility study of a solar UAV for wildfire surveillance in mainland Portugal, built on Dymos and OpenMDAO. Aircraft, scenarios and risk fields are YAML files. The full report is [`relatorio/report.pdf`](relatorio/report.pdf). Code comments and the detailed [README](README.md) are in Portuguese.

## Headline

Still air, clear sky, 20-minute response, 95 % of the area burned in 2011-2024 (ICNF): AtlantikSolar needs 54 zones and 162 drones, with a narrow night-energy margin. A 6 m/s headwind raises that to 384 drones, and a clearness index of 0.8 removes night operation. The report lists everything the model does not consider.

## Run

```bash
pip install -r requirements.txt        # exact versions used: requirements-lock.txt
python data/build_risco_pontos.py      # downloads ICNF data
pytest
python -m src.sim.coverage --aircraft atlantiksolar --scenario excursao_base --risk portugal_icnf_areaardida
python -m src.sim.sensitivity
```

The ICNF portal data may change after the access date (5 September 2026), so a fresh download may not reproduce the numbers exactly. Use of this data requires crediting ICNF.

Licence: Apache 2.0.

Authors: João Abecasis and Rodrigo Basilio. Independent work, not affiliated with or endorsed by any institution.
