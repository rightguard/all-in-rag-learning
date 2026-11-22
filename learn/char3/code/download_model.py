# # 本地模型就绪检查

# import os
# from tqdm.auto import tqdm

# from model_manager import BGE_MODEL_PATH, SIGLIP2_MODEL_PATH

# REQUIRED_FILES = {
#     BGE_MODEL_PATH: ["config.json", "tokenizer.json", "model.safetensors"],
#     SIGLIP2_MODEL_PATH: ["config.json", "preprocessor_config.json", "tokenizer.json", "model.safetensors"],
# }


# def check_model(model_dir: str, required: list) -> bool:
#     if not os.path.isdir(model_dir):
#         print(f"[缺失] 模型目录不存在: {model_dir}")
#         return False

#     ok = True
#     for filename in tqdm(required, desc=f"检查 {os.path.basename(model_dir)}", unit="文件"):
#         path = os.path.join(model_dir, filename)
#         if os.path.isfile(path) and os.path.getsize(path) > 0:
#             size_mb = os.path.getsize(path) / (1024 * 1024)
#             print(f"  [OK] {filename} ({size_mb:.1f} MB)")
#         else:
#             print(f"  [缺失] {filename}")
#             ok = False
#     return ok


# def main() -> None:
#     results = {}
#     for model_dir, required in REQUIRED_FILES.items():
#         results[model_dir] = check_model(model_dir, required)

#     print("\n=== 检查结果 ===")
#     all_ok = True
#     for model_dir, ok in results.items():
#         print(f"{'[就绪]' if ok else '[未就绪]'} {model_dir}")
#         all_ok = all_ok and ok

#     if all_ok:
#         print("\n✅ 两个本地模型均已就绪，可以直接运行 char3 代码。")
#     else:
#         print("\n❌ 有模型文件缺失，请先确认模型目录完整。")


# if __name__ == "__main__":
#     main()
