import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score


def binary_metrics(labels, scores):
    labels = labels.cpu().numpy()
    scores = scores.detach().cpu().numpy()
    predicted = (scores >= 0.5).astype(int)
    true_positive = np.sum((labels == 1) & (predicted == 1))
    true_negative = np.sum((labels == 0) & (predicted == 0))
    false_positive = np.sum((labels == 0) & (predicted == 1))
    false_negative = np.sum((labels == 1) & (predicted == 0))
    sensitivity = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    specificity = true_negative / (true_negative + false_positive) if true_negative + false_positive else 0.0
    f1 = 2 * precision * sensitivity / (precision + sensitivity) if precision + sensitivity else 0.0
    return {
        "AUC": roc_auc_score(labels, scores), "AUCPR": average_precision_score(labels, scores),
        "ACC": (true_positive + true_negative) / len(labels), "SN": sensitivity,
        "PR": precision, "SP": specificity, "F1": f1,
    }


def sample_ranking_scenarios(test_positives, global_adjacency, num_drugs, num_microbes, num_diseases, num_negatives=9):
    scenarios = [[] for _ in range(4)]
    training_negative_mask = (global_adjacency == 0).clone()

    def sample(candidates):
        if len(candidates) >= num_negatives:
            return candidates[torch.randperm(len(candidates))[:num_negatives]]
        return candidates[torch.randint(0, len(candidates), (num_negatives,))]

    for drug_id, microbe_id, disease_id in test_positives.t().tolist():
        positive = torch.tensor([[drug_id], [microbe_id], [disease_id]])
        drug_choices = sample(torch.nonzero(global_adjacency[:, microbe_id, disease_id] == 0).flatten())
        microbe_choices = sample(torch.nonzero(global_adjacency[drug_id, :, disease_id] == 0).flatten())
        disease_choices = sample(torch.nonzero(global_adjacency[drug_id, microbe_id, :] == 0).flatten())
        random_choices = []
        while len(random_choices) < num_negatives:
            candidate = [torch.randint(num_drugs, (1,)).item(), torch.randint(num_microbes, (1,)).item(), torch.randint(num_diseases, (1,)).item()]
            if global_adjacency[candidate[0], candidate[1], candidate[2]] == 0:
                random_choices.append(candidate)
        negatives = [
            torch.stack([drug_choices, torch.full_like(drug_choices, microbe_id), torch.full_like(drug_choices, disease_id)]),
            torch.stack([torch.full_like(microbe_choices, drug_id), microbe_choices, torch.full_like(microbe_choices, disease_id)]),
            torch.stack([torch.full_like(disease_choices, drug_id), torch.full_like(disease_choices, microbe_id), disease_choices]),
            torch.tensor(random_choices).t(),
        ]
        for index, negative in enumerate(negatives):
            scenarios[index].append(torch.cat([positive, negative], dim=1))
            training_negative_mask[negative[0], negative[1], negative[2]] = False
    return scenarios, training_negative_mask


def hard_negative_sampling(train_adjacency, allowed_negative_mask, num_drugs, num_microbes, num_diseases):
    positives = torch.nonzero(train_adjacency == 1).t()
    negatives = torch.zeros_like(positives)
    choices = torch.randint(0, 4, (positives.size(1),))
    for index, (drug_id, microbe_id, disease_id) in enumerate(positives.t().tolist()):
        while True:
            candidate = [drug_id, microbe_id, disease_id]
            if choices[index] == 0:
                candidate[0] = torch.randint(num_drugs, (1,)).item()
            elif choices[index] == 1:
                candidate[1] = torch.randint(num_microbes, (1,)).item()
            elif choices[index] == 2:
                candidate[2] = torch.randint(num_diseases, (1,)).item()
            else:
                candidate = [torch.randint(num_drugs, (1,)).item(), torch.randint(num_microbes, (1,)).item(), torch.randint(num_diseases, (1,)).item()]
            if allowed_negative_mask[candidate[0], candidate[1], candidate[2]]:
                negatives[:, index] = torch.tensor(candidate)
                break
    return positives, negatives


def ranking_metrics(model, fused_features, queries, device):
    list_size = queries[0].size(1)
    scores = model.decode_batch(fused_features, torch.cat(queries, dim=1).t().to(device))
    scores = scores.view(len(queries), list_size).detach().cpu().numpy()
    totals = {f"{metric}@{cutoff}": 0.0 for metric in ("Hit", "NDCG") for cutoff in (1, 3, 5)}
    for row in scores:
        rank = np.argsort(np.argsort(-row))[0] + 1
        for cutoff in (1, 3, 5):
            if rank <= cutoff:
                totals[f"Hit@{cutoff}"] += 1
                totals[f"NDCG@{cutoff}"] += 1 / np.log2(rank + 1)
    return {key: value / len(queries) for key, value in totals.items()}
