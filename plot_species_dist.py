import numpy as np
import matplotlib.pyplot as plt

data = np.load('species/species_train.npz')

train_ids = data['train_ids']

species_ids, species_counts = np.unique(train_ids, return_counts=True)

plt.figure(figsize=(7, 5))
plt.plot(np.sort(species_counts))
plt.yscale("log")
plt.xlabel("Sorted ID")
plt.ylabel("Number of Observations")
plt.title("Distribution of observations over species")
plt.grid(alpha=0.3)
plt.savefig("species/distribution_of_observations.png")
plt.show()