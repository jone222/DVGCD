"""Five-fold binary classification experiment (from the original traingrate.py)."""
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import KFold

from dvgcd.config import DATA_DIR, DEVICE, TrainConfig
from dvgcd.data import load_dataset
from dvgcd.evaluation import binary_metrics
from dvgcd.model import DVGCDModel
from dvgcd.training import TripletDataset, build_hyperedges, contrastive_loss, set_seed

warnings.filterwarnings("ignore")


def train_one_fold(fold, train_adjacency, test_adjacency, global_adjacency, drug_features, drug_similarity, microbe_similarity, disease_similarity, dimensions, config):
    num_drugs, num_microbes, _ = dimensions
    association_edges, similarity_edges = [
        edge.to(DEVICE) for edge in build_hyperedges(train_adjacency, drug_similarity, microbe_similarity, disease_similarity, config.knn_k)
    ]
    drug_features, microbe_similarity, disease_similarity = (
        drug_features.to(DEVICE), microbe_similarity.to(DEVICE), disease_similarity.to(DEVICE)
    )
    train_positives = torch.nonzero(train_adjacency == 1).t()
    test_positives = torch.nonzero(test_adjacency == 1).t()
    negative_candidates = torch.nonzero(global_adjacency == 0).t()
    shuffled = negative_candidates[:, torch.randperm(negative_candidates.size(1))]
    test_negatives = shuffled[:, : test_positives.size(1) * config.negative_ratio]
    train_pool = shuffled[:, test_positives.size(1) * config.negative_ratio :]
    train_negatives = train_pool[:, torch.randperm(train_pool.size(1))[: train_positives.size(1) * config.negative_ratio]]

    model = DVGCDModel(drug_features.size(1), microbe_similarity.size(1), disease_similarity.size(1), config.hidden_dim, config.num_layers, config.dropout_rate, num_drugs, num_microbes).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=config.learning_rate)
    criterion = nn.BCELoss()
    train_loader = torch.utils.data.DataLoader(TripletDataset(train_positives, train_negatives), batch_size=config.batch_size, shuffle=True)

    for epoch in range(config.epochs):
        model.train()
        optimizer.zero_grad()
        view_one, view_two, fused_features, gate = model.encode_graph(drug_features, microbe_similarity, disease_similarity, association_edges, similarity_edges)
        supervised_loss = sum(
            criterion(model.decode_batch(fused_features, triplets.to(DEVICE)), labels.to(DEVICE)) * triplets.size(0)
            for triplets, labels in train_loader
        ) / len(train_loader.dataset)
        loss = config.lambda_supervised * supervised_loss + config.lambda_contrastive * contrastive_loss(view_one, view_two, config.temperature)
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 50 == 0:
            print(f"Fold {fold + 1} | Epoch {epoch + 1:03d}/{config.epochs} | Loss: {loss.item():.4f} | Gate: {gate.mean().item():.4f}")

    model.eval()
    with torch.no_grad():
        _, _, fused_features, _ = model.encode_graph(drug_features, microbe_similarity, disease_similarity, association_edges, similarity_edges)
        test_loader = torch.utils.data.DataLoader(TripletDataset(test_positives, test_negatives), batch_size=config.batch_size)
        labels, scores = [], []
        for triplets, batch_labels in test_loader:
            labels.append(batch_labels)
            scores.append(model.decode_batch(fused_features, triplets.to(DEVICE)))
    metrics = binary_metrics(torch.cat(labels), torch.cat(scores))
    print(f"Fold {fold + 1}: " + " | ".join(f"{name}: {value:.4f}" for name, value in metrics.items()))
    return metrics


def main():
    config = TrainConfig()
    set_seed(config.seed)
    print(f"DVGCD binary classification | device: {DEVICE}")
    adjacency, drug_features, drug_similarity, microbe_similarity, disease_similarity, *dimensions = load_dataset(DATA_DIR)
    positives = torch.nonzero(adjacency == 1).t()
    folds = KFold(n_splits=config.num_folds, shuffle=True, random_state=config.seed)
    results = []
    for fold, (train_ids, test_ids) in enumerate(folds.split(range(positives.size(1)))):
        train_adjacency, test_adjacency = torch.zeros_like(adjacency), torch.zeros_like(adjacency)
        train_adjacency[tuple(positives[:, train_ids])] = 1.0
        test_adjacency[tuple(positives[:, test_ids])] = 1.0
        results.append(train_one_fold(fold, train_adjacency, test_adjacency, adjacency, drug_features, drug_similarity, microbe_similarity, disease_similarity, dimensions, config))
    print("\nFive-fold mean +/- std")
    for metric in results[0]:
        values = [result[metric] for result in results]
        print(f"{metric}: {np.mean(values):.4f} +/- {np.std(values, ddof=1):.4f}")


if __name__ == "__main__":
    main()
