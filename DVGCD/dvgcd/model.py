import torch
import torch.nn as nn
import torch.nn.functional as functional
from torch_geometric.nn import HypergraphConv


class BioEncoder(nn.Module):
    def __init__(self, drug_dim, microbe_dim, disease_dim, hidden_dim, dropout):
        super().__init__()
        self.drug_projection = nn.Linear(drug_dim, hidden_dim)
        self.microbe_projection = nn.Linear(microbe_dim, hidden_dim)
        self.disease_projection = nn.Linear(disease_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, drug_features, microbe_features, disease_features):
        features = torch.cat(
            [
                self.drug_projection(drug_features),
                self.microbe_projection(microbe_features),
                self.disease_projection(disease_features),
            ],
            dim=0,
        )
        return self.dropout(features)


class DualViewHGNN(nn.Module):
    def __init__(self, hidden_dim, num_layers, dropout):
        super().__init__()
        self.association_convolutions = nn.ModuleList(
            [HypergraphConv(hidden_dim, hidden_dim) for _ in range(num_layers)]
        )
        self.similarity_convolutions = nn.ModuleList(
            [HypergraphConv(hidden_dim, hidden_dim) for _ in range(num_layers)]
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, node_features, association_edges, similarity_edges):
        association_view = node_features
        similarity_view = node_features
        for convolution in self.association_convolutions:
            association_view = self.dropout(functional.relu(convolution(association_view, association_edges)))
        for convolution in self.similarity_convolutions:
            similarity_view = self.dropout(functional.relu(convolution(similarity_view, similarity_edges)))
        return association_view, similarity_view


class GatedFusion(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.gate = nn.Linear(hidden_dim * 2, hidden_dim)

    def forward(self, association_view, similarity_view):
        gate = torch.sigmoid(self.gate(torch.cat([association_view, similarity_view], dim=-1)))
        return gate * association_view + (1 - gate) * similarity_view, gate


class MLPDecoder(nn.Module):
    def __init__(self, hidden_dim, dropout):
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.Dropout(dropout), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim)
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 6, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, drug_embeddings, microbe_embeddings, disease_embeddings):
        base_features = torch.cat([drug_embeddings, microbe_embeddings, disease_embeddings], dim=-1)
        pair_features = torch.cat(
            [
                functional.relu(self.edge_mlp(drug_embeddings - microbe_embeddings)),
                functional.relu(self.edge_mlp(drug_embeddings - disease_embeddings)),
                functional.relu(self.edge_mlp(microbe_embeddings - disease_embeddings)),
            ],
            dim=-1,
        )
        return self.classifier(torch.cat([base_features, pair_features], dim=-1)).squeeze(-1)


class DVGCDModel(nn.Module):
    def __init__(self, drug_dim, microbe_dim, disease_dim, hidden_dim, num_layers, dropout, num_drugs, num_microbes):
        super().__init__()
        self.num_drugs = num_drugs
        self.num_microbes = num_microbes
        self.bio_encoder = BioEncoder(drug_dim, microbe_dim, disease_dim, hidden_dim, dropout)
        self.hgnn_encoder = DualViewHGNN(hidden_dim, num_layers, dropout)
        self.fusion = GatedFusion(hidden_dim)
        self.decoder = MLPDecoder(hidden_dim, dropout)

    def encode_graph(self, drug_features, microbe_features, disease_features, association_edges, similarity_edges):
        node_features = self.bio_encoder(drug_features, microbe_features, disease_features)
        association_view, similarity_view = self.hgnn_encoder(node_features, association_edges, similarity_edges)
        fused_features, gate = self.fusion(association_view, similarity_view)
        return association_view, similarity_view, fused_features, gate

    def decode_batch(self, fused_features, triplets):
        drug_ids = triplets[:, 0]
        microbe_ids = triplets[:, 1] + self.num_drugs
        disease_ids = triplets[:, 2] + self.num_drugs + self.num_microbes
        return self.decoder(fused_features[drug_ids], fused_features[microbe_ids], fused_features[disease_ids])
