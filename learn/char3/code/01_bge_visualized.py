# 使用本地 siglip2_base（图像）+ bge_small_zh_v1.5（文本）。


from tqdm.auto import tqdm

from model_manager import C3_IMAGE_DIR, LocalMultimodalEncoder, print_device_info, resolve_device

TEXT = "datawhale开源组织的logo"
IMAGE_1 = f"{C3_IMAGE_DIR}/datawhale01.png"
IMAGE_2 = f"{C3_IMAGE_DIR}/datawhale02.png"

# 1. 初始化本地多模态模型
device = resolve_device()
print_device_info(device)
encoder = LocalMultimodalEncoder(device=device)

# 2. 批量编码（tqdm 展示进度）
tasks = [
    ("纯文本", dict(text=TEXT)),
    ("纯图像1", dict(image=IMAGE_1)),
    ("图文结合1", dict(image=IMAGE_1, text=TEXT)),
    ("纯图像2", dict(image=IMAGE_2)),
    ("图文结合2", dict(image=IMAGE_2, text=TEXT)),
]

embeddings = {}
for name, kwargs in tqdm(tasks, desc="编码文本 / 图像 / 图文", unit="条"):
    embeddings[name] = encoder.encode(**kwargs)[0]

text_emb = embeddings["纯文本"]
img_emb_1 = embeddings["纯图像1"]
multi_emb_1 = embeddings["图文结合1"]
img_emb_2 = embeddings["纯图像2"]
multi_emb_2 = embeddings["图文结合2"]

# 3. 计算相似度
sim_1 = img_emb_1 @ img_emb_2.T
sim_2 = img_emb_1 @ multi_emb_1.T
sim_3 = text_emb @ multi_emb_1.T
sim_4 = multi_emb_1 @ multi_emb_2.T

print("\n=== 相似度计算结果 ===")
print(f"纯图像 vs 纯图像: {sim_1}")
print(f"图文结合1 vs 纯图像: {sim_2}")
print(f"图文结合1 vs 纯文本: {sim_3}")
print(f"图文结合1 vs 图文结合2: {sim_4}")

# 4. 向量信息分析
print("\n=== 嵌入向量信息 ===")
print(f"多模态向量维度: {len(multi_emb_1)}")
print(f"图像向量维度: {len(img_emb_1)}")
print(f"多模态向量示例 (前10个元素): {multi_emb_1[:10]}")
print(f"图像向量示例 (前10个元素):   {img_emb_1[:10]}")
