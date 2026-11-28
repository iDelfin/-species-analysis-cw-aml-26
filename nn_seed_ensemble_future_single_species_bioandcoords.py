import csv
import random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, roc_curve, average_precision_score, confusion_matrix

RESULTS = Path('future_ensemble_results')

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 0  # data seed- train/validation split
LEARNING_RATE = 5e-3
BATCH_SIZE = 512
NUM_HIDDEN_LAYERS = 3
HIDDEN_DIM = 128
DROPOUT_KEEP = 0.85
METRIC_KEYS = ['ave_pre', 'roc_auc', 'tss', 'sensitivity', 'specificity']
seeds = [0, 1, 2]


def training_set_inputs_single():
    data = np.load('climate/preprocessed_species_bio.npz')  # rows with climate
    X_new = data['X_train']
    return X_new, data['id'], data['y_train'].astype(np.float32)

def test_set_inputs():
    test = np.load('species/preprocessed_cells_test.npz')
    X_test, y_test, cell_test = test['X_test'], test['y_test'], test['cell_test']
    rows = np.arange(len(X_test))  # position
    env_grid = np.load('climate/future_bioclim_h3_res4.npz')['future_env_grid']
    env_test = env_grid[cell_test]
    land = ~np.isnan(env_test).any(axis=1)  # cells with climate
    X = np.column_stack([X_test, env_test])
    return X[land], y_test[land], rows[land]

def inputs_targets_single(which_X, which_ids, which_y):
    inputs = torch.from_numpy(np.column_stack([which_X, which_ids])).to(torch.float32).to(DEVICE)  # species index last
    targets = torch.from_numpy(which_y).to(torch.float32).to(DEVICE)
    return TensorDataset(inputs, targets)

def make_data_loaders_single(X_train, ids_train, y_train, batch_size=BATCH_SIZE, seed=SEED):
    train_gen = torch.Generator().manual_seed(seed)
    return DataLoader(inputs_targets_single(X_train, ids_train, y_train), batch_size=batch_size,
                      shuffle=True, generator=train_gen)

class SingleSpeciesMLP(nn.Module):
    def __init__(
            self, num_species=500, num_inputs=12,
            num_hidden_layers=NUM_HIDDEN_LAYERS, hidden_dim=HIDDEN_DIM, embedding_dim=32,
            activation=nn.ReLU, dropout_keep=DROPOUT_KEEP):

        super().__init__()
        self.num_inputs = num_inputs
        self.num_hidden_layers = num_hidden_layers
        self.hidden_dim = hidden_dim
        self.species_embed = nn.Embedding(num_species, embedding_dim)

        layers = []
        input_dim = num_inputs + embedding_dim
        for _ in range(num_hidden_layers):
            layers.append(nn.Linear(input_dim, hidden_dim))
            if dropout_keep is not None:
                layers.append(nn.Dropout(p=1.0 - dropout_keep))
            layers.append(activation())
            input_dim = hidden_dim

        layers.append(nn.Linear(input_dim, 1))
        self.model = nn.Sequential(*layers)
        for layer in self.model.modules():
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, inputs):
        input_feats = inputs[:, :self.num_inputs]
        species_idx = inputs[:, self.num_inputs].to(torch.long)
        species_emb = self.species_embed(species_idx)
        inputs_emb = torch.cat([input_feats, species_emb], dim=-1)
        return self.model(inputs_emb).squeeze(-1)

def train_model_single(model, train_data, num_epochs, learning_rate=LEARNING_RATE):
    optimiser = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()
    for epoch in range(1, num_epochs + 1):
        model.train()
        for inputs, targets in train_data:
            optimiser.zero_grad()
            loss = criterion(model(inputs), targets)
            loss.backward()
            optimiser.step()

def reset_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def single_species_predict_valid(model, input, batch_size=1024):
    model.eval()
    device=DEVICE
    examples = len(input)
    probs = []

    with torch.no_grad():
        for i in range(0, examples, batch_size):
                input_tens = torch.as_tensor(input[i : i+batch_size], dtype=torch.float32, device=device)
                probs.append(torch.sigmoid(model(input_tens)).cpu().detach().numpy())


    return np.concatenate(probs)

def single_species_predict_test(model, input, batch_size=1024):
    model.eval()
    device = DEVICE
    examples = len(input)
    probs = np.zeros((examples, 500))
    input_tens = torch.as_tensor(input, dtype=torch.float32, device=DEVICE)

    with torch.no_grad():
        for species in range(500):
            species_col = torch.full((examples, 1), species, dtype=torch.float32, device=DEVICE)
            species_in = torch.cat([input_tens, species_col], dim=1)
            species_prob = []
            for i in range(0, examples, batch_size):
                species_prob.append(torch.sigmoid(model(species_in[i : i + batch_size])).cpu().numpy().reshape(-1))
            probs[:, species] = np.concatenate(species_prob)
    return probs

def rows_to_matrix(values, ids, num_species=500):
    matrix = np.zeros((len(values), num_species), dtype=np.float32)
    mask = np.zeros((len(values), num_species), dtype=np.float32)
    matrix[np.arange(len(values)), ids] = values
    mask[np.arange(len(values)), ids] = 1.0
    return matrix, mask

def optimise_thresholds_multi(probs_valid, y_valid, valid_mask):
    thresholds = np.full(y_valid.shape[1], 0.5)
    for species in range(y_valid.shape[1]):
        mask = valid_mask[:, species].astype(bool)
        targs = y_valid[mask, species]
        probs = probs_valid[mask, species]
        if (targs == 1).sum() < 3 or (targs == 0).sum() < 3:
            continue
        false_pos_rate, true_pos_rate, threshold = roc_curve(targs, probs)
        true_skill_stat = true_pos_rate - false_pos_rate
        thresh_idx = int(np.argmax(true_skill_stat))
        if true_skill_stat[thresh_idx] > 0 and np.isfinite(threshold[thresh_idx]):
            thresholds[species] = threshold[thresh_idx]
    return thresholds

def per_species_metrics_multi(probs, targets, thresholds, mask=None):
    metrics = {key: np.full(targets.shape[1], np.nan) for key in METRIC_KEYS}

    for species in range(targets.shape[1]):
        if mask is not None:
            mask_m = mask[:, species].astype(bool)
            targs = targets[mask_m, species].astype(int)
            probs_p = probs[mask_m, species]
        else:
            targs = targets[:, species].astype(int)
            probs_p = probs[:, species]
        if len(np.unique(targs)) < 2:
            continue

        predicts = (probs_p >= thresholds[species]).astype(int)
        tru_pos, fal_neg, fal_pos, tru_neg = confusion_matrix(targs, predicts, labels=[1, 0]).ravel()
        sensitivity = tru_pos / (tru_pos + fal_neg)
        specificity = tru_neg / (tru_neg + fal_pos)

        metrics['roc_auc'][species] = roc_auc_score(targs, probs_p)
        metrics['ave_pre'][species] = average_precision_score(targs, probs_p)
        metrics['tss'][species] = sensitivity + specificity - 1.0
        metrics['sensitivity'][species] = sensitivity
        metrics['specificity'][species] = specificity
    return metrics

def macro(metrics):
    return {key: float(np.nanmean(metrics[key])) for key in METRIC_KEYS}


# Training and evaluation
RESULTS.mkdir(exist_ok=True)

X, ids, y = training_set_inputs_single()
stratify_criteria = ids.astype(str) + '_' + y.astype(int).astype(str)
X_train, X_valid, ids_train, ids_valid, y_train, y_valid_rows = train_test_split(
    X, ids, y, test_size=0.25, random_state=SEED, shuffle=True, stratify=stratify_criteria)
y_valid, valid_mask = rows_to_matrix(y_valid_rows, ids_valid)

X_test, y_test, test_rows = test_set_inputs()
X_test = np.nan_to_num(X_test).astype(np.float32)

table = []
probs_valid_all = []
probs_test_sum = np.zeros(y_test.shape, dtype=np.float64)
probs_test_sumsq = np.zeros(y_test.shape, dtype=np.float64)

for seed in seeds:
    name = f'single_sp_depth_{NUM_HIDDEN_LAYERS}__width_{HIDDEN_DIM}__inputs_12__epochs_22__dropout_{DROPOUT_KEEP}__seed_{seed}'
    weights_path = RESULTS / f'{name}_weights.pt'
    reset_seeds(seed)  # weight init, dropout and batch order change with the seed
    model = SingleSpeciesMLP().to(DEVICE)

    if weights_path.exists():
        model.load_state_dict(torch.load(weights_path, map_location=DEVICE))
    else:
        train_loader = make_data_loaders_single(X_train, ids_train, y_train, seed=seed)
        train_model_single(model, train_loader, 22)
        torch.save(model.state_dict(), weights_path)

    probs_valid, _ = rows_to_matrix(single_species_predict_valid(model, np.column_stack([X_valid, ids_valid])), ids_valid)
    probs_valid_all.append(probs_valid)
    thresholds = optimise_thresholds_multi(probs_valid, y_valid, valid_mask)
    valid_metrics = macro(per_species_metrics_multi(probs_valid, y_valid, thresholds, mask=valid_mask))

    probs_test = single_species_predict_test(model, X_test)
    test_species = per_species_metrics_multi(probs_test, y_test, thresholds)
    probs_test_sum += probs_test
    probs_test_sumsq += probs_test.astype(np.float64) ** 2
    del probs_test

    test_metrics = macro(test_species)
    table.append([f'seed_{seed}', valid_metrics, test_metrics])
    print(f'  seed {seed}: valid MAP {valid_metrics["ave_pre"]:.4f} | test MAP {test_metrics["ave_pre"]:.4f}, '
            f'AUC {test_metrics["roc_auc"]:.4f}, TSS {test_metrics["tss"]:.4f}', flush=True)

# Ensemble- average prob of seeds
n = len(seeds)
probs_valid_ens = np.mean(probs_valid_all, axis=0)
thresholds_ens = optimise_thresholds_multi(probs_valid_ens, y_valid, valid_mask)
valid_metrics = macro(per_species_metrics_multi(probs_valid_ens, y_valid, thresholds_ens, mask=valid_mask))
probs_test_ens = (probs_test_sum / n).astype(np.float32)
probs_test_std = np.sqrt(np.maximum(probs_test_sumsq / n - (probs_test_sum / n) ** 2, 0)).astype(np.float32)  # disagreeement
test_species = per_species_metrics_multi(probs_test_ens, y_test, thresholds_ens)
table.append([f'ensemble_{n}_seeds', valid_metrics, macro(test_species)])

# Macro summary
summary = []
for label, v, t in table:
    row = [label, v['ave_pre'], v['roc_auc']] + [t[k] for k in METRIC_KEYS]
    summary.append(row)

tag = f'single_species_bio_coords_land_{n}seeds'
with (RESULTS / f'summary_nn_{tag}.csv').open('w', newline='', encoding='utf-8') as handle:
    writer = csv.writer(handle)
    writer.writerow(['model', 'valid_map', 'valid_auc'] + [f'test_{k}' for k in METRIC_KEYS])
    writer.writerows(summary)

pres_abs = probs_test_ens >= thresholds_ens
np.savez(RESULTS / f'predictions_nn_{tag}.npz', probs_mean=probs_test_ens.astype(np.float16), probs_std=probs_test_std.astype(np.float16), pres_abs=pres_abs, thresholds=thresholds_ens, test_rows=test_rows, seeds=seeds)
