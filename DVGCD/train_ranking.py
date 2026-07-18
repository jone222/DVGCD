"""Five-fold ranking experiment for drug, microbe, disease, and random scenarios."""
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import KFold

from dvgcd.config import DATA_DIR, DEVICE, TrainConfig
from dvgcd.data import load_dataset
from dvgcd.evaluation import hard_negative_sampling, ranking_metrics, sample_ranking_scenarios
from dvgcd.model import DVGCDModel
from dvgcd.training import TripletDataset, build_hyperedges, contrastive_loss, set_seed

warnings.filterwarnings("ignore")


def train_one_fold(fold, train_adjacency, test_adjacency, global_adjacency, drug_features, drug_similarity, microbe_similarity, disease_similarity, dimensions, config):
    num_drugs, num_microbes, num_diseases = dimensions
    set_seed(config.seed + fold)
    test_positives = torch.nonzero(test_adjacency == 1).t()
    scenarios, allowed_negatives = sample_ranking_scenarios(test_positives, global_adjacency, num_drugs, num_microbes, num_diseases)
    train_positives, train_negatives = hard_negative_sampling(train_adjacency, allowed_negatives, num_drugs, num_microbes, num_diseases)
    association_edges, similarity_edges = [
        edge.to(DEVICE) for edge in build_hyperedges(train_adjacency, drug_similarity, microbe_similarity, disease_similarity, config.knn_k)
    ]
    drug_features, microbe_similarity, disease_similarity = drug_features.to(DEVICE), microbe_similarity.to(DEVICE), disease_similarity.to(DEVICE)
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
        if (epoch + 1) % 100 == 0:
            print(f"Fold {fold + 1} | Epoch {epoch + 1:03d}/{config.epochs} | Loss: {loss.item():.4f} | Gate: {gate.mean().item():.4f}")

    names = ("S1_Drug", "S2_Microbe", "S3_Disease", "S4_Random")
    model.eval()
    with torch.no_grad():
        _, _, fused_features, _ = model.encode_graph(drug_features, microbe_similarity, disease_similarity, association_edges, similarity_edges)
        result = {f"{name}_{metric}": value for name, queries in zip(names, scenarios) for metric, value in ranking_metrics(model, fused_features, queries, DEVICE).items()}
    for name in names:
        print(f"Fold {fold + 1} | {name}: " + " | ".join(f"{metric}: {result[f'{name}_{metric}']:.4f}" for metric in ("Hit@1", "Hit@3", "Hit@5", "NDCG@3", "NDCG@5")))
    return result


def main():
    config = TrainConfig()
    set_seed(config.seed)
    print(f"DVGCD ranking evaluation | device: {DEVICE}")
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
    for scenario in ("S1_Drug", "S2_Microbe", "S3_Disease", "S4_Random"):
        print(f"[{scenario}]")
        for metric in ("Hit@1", "Hit@3", "Hit@5", "NDCG@1", "NDCG@3", "NDCG@5"):
            values = [result[f"{scenario}_{metric}"] for result in results]
            print(f"{metric}: {np.mean(values):.4f} +/- {np.std(values, ddof=1):.4f}")


if __name__ == "__main__":
    main()
