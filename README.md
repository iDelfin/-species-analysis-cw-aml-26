# Species Analysis

We compare a Random Forest, a single species MLP, a multi species MLP and seed ensembles of the MLPs, each trained on three input sets:

| Input set | Features |
|---|---|
| Location | 4 (sin/cos of latitude and longitude) |
| Climate | 8 (WorldClim BIOs and elevation) |
| Location + Climate | 12 |

Models are evaluated against IUCN ranges on the land test points, and the single species ensemble model is applied to the 2041-2060 SSP2-4.5 (MPI-ESM1-2-HR) climate.

## Setup (Create virtual env and install libraries)

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

All scripts use paths relative to the 28/ folder.

## Order of Scripts

### 1. Preprocessing (Requires internet connection to fetch taxonomy data from https://api.gbif.org/v1/species/match)

```
python preprocessing.py
```

saves the outputs to `species/` and `climate/`:

### 2. Random Forest

```
python randomforestBio.py
python randomforestCoord.py
python randomforestCoordBio.py
```

### 3. Neural networks

```
python neural_network_multi_species_bio.py
python neural_network_multi_species_bioandcoords.py
python neural_network_multi_species_coords.py
python neural_network_single_species_bio.py
python neural_network_single_species_bioandcoords.py
python neural_network_single_species_coords.py
```

### 4. Neural networks seed ensemble

```
python nn_seed_ensemble_single_species_coords.py
python nn_seed_ensemble_single_species_bio.py
python nn_seed_ensemble_single_species_bioandcoords.py
python nn_seed_ensemble_multi_species_coords.py
python nn_seed_ensemble_multi_species_bio.py
python nn_seed_ensemble_multi_species_bioandcoords.py
python nn_seed_ensemble_future_single_species_bio.py
python nn_seed_ensemble_future_single_species_bioandcoords.py
```

### 5. Evaluation and Figures

```
python plot_currentpred_climate_map.py # Show plot
python plot_futurepred_climate_map.py  # Show plot
python stats_and_plots.py # Show stats and plots for NN
python plot_species_dist.py # Save dist of observation of species figure
```

## Folder structure

```text
28
├── .gitattributes
├── .gitignore
├── neural_network_multi_species_bio.py
├── neural_network_multi_species_bioandcoords.py
├── neural_network_multi_species_coords.py
├── neural_network_single_species_bio.py
├── neural_network_single_species_bioandcoords.py
├── neural_network_single_species_coords.py
├── nn_seed_ensemble_future_single_species_bio.py
├── nn_seed_ensemble_future_single_species_bioandcoords.py
├── nn_seed_ensemble_multi_species_coords.py
├── nn_seed_ensemble_multi_species_bio.py
├── nn_seed_ensemble_multi_species_bioandcoords.py
├── nn_seed_ensemble_single_species_coords.py
├── nn_seed_ensemble_single_species_bio.py
├── nn_seed_ensemble_single_species_bioandcoords.py
├── plot_currentpred_climate_map.py
├── plot_futurepred_climate_map.py
├── plot_species_dist.py
├── preprocessing.py            # all preprocessing
├── randomforestBio.py          # Random Forest
├── randomforestCoord.py        # Random Forest
├── randomforestCoordBio.py     # Random Forest
├── README.md
├── requirements.txt
├── stats_and_plots.py
├── climate/
│   ├── wc2.1_10m_bio/          # WorldClim 2.1, 10 min and elevation
│   ├── future_wc2.1_10m_bio/   # WorldClim CMIP6 MPI-ESM1-2-HR SSP2-4.5, 2041-2060
│   └── *.npz                   # created by preprocessing.py
├── species/
│   ├── species_train.npz       # provided training data
│   ├── species_train_extra.npz # provided extra data (used for taxonomy names)
│   ├── species_test.npz        # provided test data
│   └── preprocessed_*.npz      # created by preprocessing.py
│   └── species_taxonomy.csv    # created by preprocessing.py
├── ensemble_results/           # created by nn_seed_ensemble scripts
├── future_ensemble_results/    # created by nn_seed_ensemble_future scripts
├── NN_results/                 # results for NN scripts are saved here
└── report/                     # LaTeX source for the report
```

## Data sources

- iNaturalist training data and IUCN test ranges provided
- WorldClim 2.1: historical bioclimatic variables and CMIP6 future projections https://worldclim.org/
- GBIF Backbone Taxonomy: taxonomic class of each species https://www.gbif.org/dataset/d7dddbf4-2cf0-4f39-9b2a-bb099caae36c
