from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional


NUM_DRUGS = 270
NUM_MICROBES = 58
NUM_DISEASES = 167


def load_dataset(data_dir: Path):
    """Load the DVGCD association tensor and node features from Data/."""
    data_dir = Path(data_dir)
    required_files = (
        "adj_del_4mic_myid.txt",
        "drug_embeddings_chemberta77M_384.npy",
        "dis_sim.txt",
        "mic_sim_NinimHMDA.txt",
    )
    missing = [name for name in required_files if not (data_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing data files in {data_dir}: {', '.join(missing)}")

    associations = np.loadtxt(data_dir / "adj_del_4mic_myid.txt", dtype=int)
    adjacency = torch.zeros((NUM_DRUGS, NUM_MICROBES, NUM_DISEASES), dtype=torch.float32)
    # The source association file can include a fourth metadata/label column.
    # DVGCD uses the first three 0-based columns as drug, microbe, and disease IDs.
    for drug_id, microbe_id, disease_id in associations[:, :3]:
        adjacency[drug_id, microbe_id, disease_id] = 1.0

    drug_embeddings = torch.from_numpy(
        np.load(data_dir / "drug_embeddings_chemberta77M_384.npy")
    ).float()
    disease_similarity = torch.from_numpy(np.loadtxt(data_dir / "dis_sim.txt")).float()
    microbe_similarity = torch.from_numpy(np.loadtxt(data_dir / "mic_sim_NinimHMDA.txt")).float()
    drug_similarity = functional.cosine_similarity(
        drug_embeddings.unsqueeze(1), drug_embeddings.unsqueeze(0), dim=2
    )

    return (
        adjacency,
        drug_embeddings,
        drug_similarity,
        microbe_similarity,
        disease_similarity,
        NUM_DRUGS,
        NUM_MICROBES,
        NUM_DISEASES,
    )
