import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import h3

species_name = 'Lepus townsendii'

# Load files
pred = np.load('future_ensemble_results/predictions_nn_single_species_bio_coords_land_3seeds.npz')
future_probs = pred['probs_mean']
cells = np.load('climate/preprocessed_test_future.npz')['cell_test']
grid_cells = np.load('climate/future_bioclim_h3_res4.npz')['grid_cells']
taxons = np.load('species/preprocessed_species.npz')['taxon_ids']
taxonomy = pd.read_csv('species/species_taxonomy.csv')

# Name - species index
match = taxonomy[taxonomy['name'] == species_name]
taxon = match['taxon_id'].values[0]
species = list(taxons).index(taxon)

# Cell index
grid = np.array([h3.cell_to_latlng(c) for c in grid_cells])
latlon = grid[cells]

# Plot
plt.figure(figsize=(12, 6))
plt.scatter(latlon[:, 1], latlon[:, 0], c=future_probs[:, species], cmap='Reds', s=1)
plt.colorbar(label='Probability of presence')
plt.title(f"{species_name}, Future predicted range  2041-2060 (SSP2-4.5)")
plt.xlabel('Longitude')
plt.ylabel('Latitude')
plt.show()