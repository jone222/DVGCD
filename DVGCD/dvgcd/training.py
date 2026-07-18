import numpy as np
import torch
import torch.nn.functional as functional


class TripletDataset(torch.utils.data.Dataset):
    def __init__(self, positive_indices, negative_indices):
        self.indices = torch.cat([positive_indices.t(), negative_indices.t()], dim=0)
        self.labels = torch.cat(
            [torch.ones(positive_indices.size(1)), torch.zeros(negative_indices.size(1))]
        )

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return self.indices[index], self.labels[index]


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def build_hyperedges(adjacency, drug_similarity, microbe_similarity, disease_similarity, k):
    num_drugs, num_microbes, num_diseases = adjacency.shape
    positive_indices = torch.nonzero(adjacency == 1).t()
    association_nodes = torch.cat(
        [positive_indices[0], positive_indices[1] + num_drugs, positive_indices[2] + num_drugs + num_microbes]
    )
    association_edges = torch.stack(
        [association_nodes, torch.arange(positive_indices.size(1)).repeat(3)], dim=0
    ).long()

    def knn_hyperedges(similarity, offset, edge_offset):
        size = similarity.size(0)
        masked = similarity - torch.eye(size, device=similarity.device) * 1e9
        _, nearest = torch.topk(masked, k=k, dim=1)
        centers = torch.arange(size, device=similarity.device).view(-1, 1)
        nodes = torch.cat([centers, nearest], dim=1).flatten() + offset
        edges = torch.arange(size, device=similarity.device).repeat_interleave(k + 1) + edge_offset
        return nodes, edges

    drug_nodes, drug_edges = knn_hyperedges(drug_similarity, 0, 0)
    microbe_nodes, microbe_edges = knn_hyperedges(microbe_similarity, num_drugs, num_drugs)
    disease_nodes, disease_edges = knn_hyperedges(disease_similarity, num_drugs + num_microbes, num_drugs + num_microbes)
    similarity_edges = torch.stack(
        [torch.cat([drug_nodes, microbe_nodes, disease_nodes]), torch.cat([drug_edges, microbe_edges, disease_edges])], dim=0
    ).long()
    return association_edges, similarity_edges


def contrastive_loss(view_one, view_two, temperature):
    view_one = functional.normalize(view_one, p=2, dim=1)
    view_two = functional.normalize(view_two, p=2, dim=1)
    similarities = torch.matmul(view_one, view_two.t()) / temperature
    labels = torch.arange(view_one.size(0), device=view_one.device)
    return (functional.cross_entropy(similarities, labels) + functional.cross_entropy(similarities.t(), labels)) / 2
