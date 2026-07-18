import os
import torch
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel
import warnings

warnings.filterwarnings('ignore')

# ==================== 配置 ====================
os.environ['TRANSFORMERS_USE_TORCH'] = '1'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['HF_HOME'] = 'D:/huggingface_cache'

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MODEL_NAME = 'DeepChem/ChemBERTa-77M-MTR'
SMILES_FILE = './drug_smiles_270.csv'
SAVE_PATH = './drug_embeddings_chemberta77M_384.npy'
MAX_LENGTH = 512
BATCH_SIZE = 16

# ==================== 加载模型 ====================
print(f"{'=' * 60}")
print(f"正在加载 ChemBERTa-77M-MTR 模型...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME).to(DEVICE)
model.eval()
for param in model.parameters():
    param.requires_grad = False

# ==================== 读取SMILES（完全匹配你的文件格式） ====================
print(f"\n正在读取SMILES文件: {SMILES_FILE}")
smiles_list = []
with open(SMILES_FILE, 'r', encoding='utf-8-sig') as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        parts = line.split(',')
        if len(parts) >= 4:
            smiles_list.append(parts[3])

# 验证数量
num_drugs = len(smiles_list)
assert num_drugs == 214, f"药物数量错误！预期270，实际{num_drugs}"
print(f"✅ 成功加载 {num_drugs} 个药物SMILES")
print(f"前3个SMILES验证:")
for i in range(3):
    print(f"  drug_id={i}: {smiles_list[i][:60]}...")

# ==================== 批量编码 ====================
print(f"\n开始批量编码...")
all_embeddings = []
for i in tqdm(range(0, num_drugs, BATCH_SIZE), desc="编码进度"):
    batch = smiles_list[i:i + BATCH_SIZE]
    inputs = tokenizer(
        batch,
        padding='max_length',
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors='pt'
    ).to(DEVICE)

    with torch.no_grad():
        outputs = model(**inputs)
        cls_emb = outputs.last_hidden_state[:, 0, :].cpu().numpy()

    all_embeddings.append(cls_emb)

# 拼接并保存
all_embeddings = np.concatenate(all_embeddings, axis=0)
np.save(SAVE_PATH, all_embeddings)

# ==================== 展示第一个药物的编码结果 ====================
print(f"\n{'=' * 60}")
print(f"🎉 编码完成！文件已保存到: {os.path.abspath(SAVE_PATH)}")
print(f"编码矩阵形状: {all_embeddings.shape}")
print(f"数据类型: {all_embeddings.dtype}")
print(f"\n🔍 第一个药物（drug_id=0）的编码前10个值:")
for i in range(10):
    print(f"  维度{i:03d}: {all_embeddings[0][i]:.8f}")

print(f"\n编码统计信息:")
print(f"  均值: {all_embeddings[0].mean():.8f}")
print(f"  标准差: {all_embeddings[0].std():.8f}")
print(f"  最小值: {all_embeddings[0].min():.8f}")
print(f"  最大值: {all_embeddings[0].max():.8f}")
print(f"{'=' * 60}")