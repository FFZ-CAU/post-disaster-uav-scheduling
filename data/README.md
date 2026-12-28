# Inspection scenarios and results

`scenario_index.csv` links each of the 36 scenarios to a base, 20 inspection sites, a terrain grid and a forecast. The files in `cases/` use zero-based raster coordinates (row, column). `issued_weather.json` records forecast cycles and assumed availability times. `goes/catalog.json` records the release times of rainfall observations for Ecuador.

## Results

- `results/regional_constructor_runs.csv` contains 972 simulations of nine methods across 36 scenarios and three seeds. Completion and return times are measured in seconds from task release, including computation and waiting.
- `results/dispatch_trajectories.json` contains 108 runs of the proposed method and three comparison runs. Figure 6 shows the first wave in Alluriquín, Ecuador (W03/L04). Figure 7 shows the second wave in Jablanica, Bosnia and Herzegovina (W05/L04).
- `results/regional_weather_windows.csv` lists the 12 release windows for the scenarios in Figures 3–5.

## Sources

- Copernicus Emergency Management Service activations [EMSR770](https://mapping.emergency.copernicus.eu/activations/EMSR770/) (Bosnia and Herzegovina), [EMSR851](https://mapping.emergency.copernicus.eu/activations/EMSR851/) (Sri Lanka) and [EMSR870](https://mapping.emergency.copernicus.eu/activations/EMSR870/) (Ecuador).
- [Copernicus DEM GLO-30](https://doi.org/10.5270/ESA-c5d3d65). Produced using Copernicus WorldDEM-30 © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018 provided under COPERNICUS by the European Union and ESA, all rights reserved. [Licence](rights/Copernicus_DEM_GLO30_public_licence.pdf).
- Site placement used [© OpenStreetMap contributors, ODbL](https://www.openstreetmap.org/copyright) and [ESA WorldCover 2021 v200, CC BY 4.0](https://esa-worldcover.org/en/data-access). © ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium.
- Archived ECMWF IFS forecasts via [Open-Meteo](https://open-meteo.com/en/docs/single-runs-api) ([terms](https://open-meteo.com/en/terms)). [EUMETNET OPERA](https://eumetnet.github.io/openradardata-documentation/1-ORD-API-overview/) and [NOAA CMORPH](https://www.ncei.noaa.gov/products/climate-data-records/precipitation-cmorph) informed window selection in Bosnia and Herzegovina and Sri Lanka. Ecuadorian dispatch also used [NOAA GOES-19 ABI rainfall](https://registry.opendata.aws/noaa-goes/). The catalogue supplies the original object keys.
