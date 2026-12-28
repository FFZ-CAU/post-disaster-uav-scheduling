# Graph-guided inspection scheduling

Use Python 3.11 on Windows or Linux. Extract both archives into the same directory so that `method/` and `data/` sit side by side. Run these commands from `method/`.

```bash
python -m pip install -r requirements.txt
python run_mission.py --data ../data --case EMSR851-20251126T094530-L01-t20_u4 --seed 1 --output ../run
```

Choose a case from `data/scenario_index.csv`, a seed of 1, 2 or 3 and a new output directory. `mission.json` records sorties, visits, returns and waits in seconds from task release. Computation counts toward the dispatch deadline, so routes can vary with processor speed.

In `engine/`, `graph.py` models competition for departure slots, `construction.py` builds and checks sorties, and `scheduling.py` selects joint assignments across two waves. `mission.py` verifies each departure against the latest available weather.
