"""GCN autoencoder with validation-node reconstruction checkpoint selection."""
from __future__ import annotations
from pathlib import Path
import random
import numpy as np

def train_embeddings(features, edge_index, folder, seed=42, split_seed=42, settings=None):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch_geometric.nn import GCNConv
    from .load_analysis_settings import write_json
    config = settings or {}
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(config.get('threads', 1))
    width = features.shape[1]
    class Encoder(nn.Module):
        def __init__(self, source, middle, target):
            super().__init__()
            self.conv1 = GCNConv(source, 512); self.bn1 = nn.BatchNorm1d(512)
            self.conv2 = GCNConv(512, middle); self.bn2 = nn.BatchNorm1d(middle)
            self.conv3 = GCNConv(middle, target)
        def forward(self, x, edge):
            x = F.relu(self.bn1(self.conv1(x, edge)))
            x = F.relu(self.bn2(self.conv2(x, edge)))
            return self.conv3(x, edge)
    # Decoder must follow the published 64 -> 256 -> 512 -> input architecture.
    class Decoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = GCNConv(64, 256); self.bn1 = nn.BatchNorm1d(256)
            self.conv2 = GCNConv(256, 512); self.bn2 = nn.BatchNorm1d(512)
            self.conv3 = GCNConv(512, width)
        def forward(self, x, edge):
            x = F.relu(self.bn1(self.conv1(x, edge)))
            x = F.relu(self.bn2(self.conv2(x, edge)))
            return self.conv3(x, edge)
    class Autoencoder(nn.Module):
        def __init__(self):
            super().__init__(); self.encoder = Encoder(width, 256, 64); self.decoder = Decoder()
        def forward(self, x, edge):
            z = self.encoder(x, edge)
            return self.decoder(z, edge), z
    model = Autoencoder().cpu()
    x = torch.tensor(np.asarray(features), dtype=torch.float32)
    edge = torch.tensor(np.asarray(edge_index), dtype=torch.long)
    order = np.random.RandomState(split_seed).permutation(len(x))
    cut = int(len(x) * config.get('training_fraction', 0.8))
    if cut <= 1 or cut >= len(x):
        raise ValueError('Invalid training/validation split.')
    tr, va = torch.tensor(order[:cut]), torch.tensor(order[cut:])
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.get('learning_rate', .003), weight_decay=config.get('weight_decay', .0001))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=150, T_mult=2)
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    best, stale, history, best_embedding = float('inf'), 0, [], None
    for epoch in range(1, config.get('max_epochs', 800) + 1):
        model.train(); optimizer.zero_grad()
        prediction, z = model(x, edge)
        mse = F.mse_loss(prediction[tr], x[tr])
        penalty = F.relu(1 - z.std(dim=0)).mean()
        loss = mse + config.get('variance_weight', .001) * penalty
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite training loss.')
        loss.backward(); optimizer.step(); scheduler.step()
        if epoch == 1 or epoch % config.get('validation_every', 20) == 0:
            model.eval()
            with torch.no_grad():
                prediction, embedding = model(x, edge)
                metric = float(F.mse_loss(prediction[va], x[va]))
            history.append(dict(epoch=epoch, validation_mse=metric))
            if metric < best:
                best, stale = metric, 0
                best_embedding = embedding.detach().numpy().copy()
                torch.save(model.state_dict(), folder / 'model_weights.pt')
            else:
                stale += 1
            if stale >= config.get('early_stop_checks', 20):
                break
    if best_embedding is None or not np.isfinite(best_embedding).all():
        raise ValueError('No finite validation checkpoint.')
    np.save(folder / 'embeddings.npy', best_embedding)
    np.savez(folder / 'node_split.npz', training=order[:cut], validation=order[cut:])
    write_json(folder / 'training_parameters.json', dict(seed=seed, split_seed=split_seed, input_width=width,
               embedding_width=64, minimum_validation_mse=best, history=history, configuration=config))
    return best_embedding
