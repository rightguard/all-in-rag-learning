"""LlamaIndex 响应评估：句子窗口检索 vs 常规分块检索。

改造要点：
- DeepSeek → .env 的 Qwen（CustomLLM，模型名原样透传，凭据不回显）；
- 远程 bge-small-en → 本地 bge_small_zh_v1.5（GPU 自动选择）；
- SimpleDirectoryReader/pypdf → PyMuPDF 提取（避免乱码）；
- 数据集与路径改 WSL 绝对路径；新生成数据集与评估报告落到 learn/char6/output；
- 节点向量化先走带 tqdm 的分批预热，再建索引，避免重复计算时无进度。
"""

import asyncio
import os
import time

from llama_index.core import Document, Settings, VectorStoreIndex
from llama_index.core.evaluation import (
    DatasetGenerator,
    FaithfulnessEvaluator,
    QueryResponseDataset,
    RelevancyEvaluator,
)
from llama_index.core.node_parser import SentenceSplitter, SentenceWindowNodeParser
from llama_index.core.postprocessor import MetadataReplacementPostProcessor
from tqdm.auto import tqdm

from model_manager import (
    DATASET_PATH,
    GENERATED_DATASET_PATH,
    REPORT_DIR,
    build_llamaindex_embeddings,
    build_llm,
    embed_nodes_with_progress,
    print_device_info,
    read_pdf_text,
)


async def evaluate_engine(name, query_engine, queries, evaluators, concurrency=None, per_call_timeout=None):
    """并发评估：每个 query 只生成一次响应，再交给各评估器打分。

    相比 BatchEvalRunner 的好处：
    - 进度按 query 完成数实时更新，不会出现 0% 卡住看不到动静；
    - 单次请求有超时（默认 90s），失败跳过并打印，不会整批挂死；
    - 并发数可调（默认 4），在服务端限流与速度之间取平衡。
    """
    concurrency = int(concurrency or os.getenv("EVAL_CONCURRENCY", "4"))
    per_call_timeout = float(per_call_timeout or os.getenv("EVAL_CALL_TIMEOUT", "90"))
    sem = asyncio.Semaphore(concurrency)
    # metric -> {query: EvaluationResult}，保留 query 维度，便于逐条对比两套检索的差异
    results = {k: {} for k in evaluators}
    stats = {"ok": 0, "gen_fail": 0, "eval_fail": 0}
    t0 = time.time()

    async def one(query: str) -> None:
        async with sem:
            try:
                response = await asyncio.wait_for(
                    query_engine.aquery(query), timeout=per_call_timeout
                )
            except Exception as exc:  # noqa: BLE001 - 单条失败不影响整批
                stats["gen_fail"] += 1
                print(f"[{name}] 生成响应失败，跳过: {exc}")
                return

            for metric, evaluator in evaluators.items():
                try:
                    result = await asyncio.wait_for(
                        evaluator.aevaluate_response(query=query, response=response),
                        timeout=per_call_timeout,
                    )
                    results[metric][query] = result
                except Exception as exc:  # noqa: BLE001
                    stats["eval_fail"] += 1
                    print(f"[{name}] {metric} 评估失败，跳过: {exc}")
            stats["ok"] += 1

    with tqdm(total=len(queries), desc=f"{name} 评估", unit="条") as pbar:
        tasks = []

        async def run_one(q: str) -> None:
            await one(q)
            pbar.update(1)

        for q in queries:
            tasks.append(asyncio.create_task(run_one(q)))
        await asyncio.gather(*tasks)

    elapsed = time.time() - t0
    print(
        f"[{name}] 完成 {stats['ok']}/{len(queries)} 条 | "
        f"生成失败 {stats['gen_fail']} | 评估失败 {stats['eval_fail']} | 耗时 {elapsed:.1f}s"
    )
    return results


async def main():
    # 0. 设备与模型
    print_device_info()
    Settings.llm = build_llm(temperature=0.1)
    Settings.embed_model, _ = build_llamaindex_embeddings()

    # 1. 加载文档（PyMuPDF 提取，避免 pypdf 对报告类 PDF 抽出乱码）
    text = read_pdf_text(desc="提取 IPCC PDF 文本")
    documents = [Document(text=text)]
    print(f"构造了 {len(documents)} 个文档对象")

    # 1.1 加载或生成响应评估数据集
    dataset_path = None
    for candidate in (DATASET_PATH, GENERATED_DATASET_PATH):
        if os.path.exists(candidate):
            dataset_path = candidate
            break

    if dataset_path:
        print(f"加载响应评估数据集: {dataset_path}")
        response_eval_dataset = QueryResponseDataset.from_json(dataset_path)
    else:
        print("生成响应评估数据集（会调用 LLM，耗时较长）...")
        dataset_generator = DatasetGenerator.from_documents(documents[:10])
        with tqdm(total=1, desc="生成评估数据集", unit="次") as pbar:
            response_eval_dataset = await dataset_generator.agenerate_dataset_from_nodes(num=15)
            pbar.update(1)
        response_eval_dataset.save_json(GENERATED_DATASET_PATH)
        print(f"评估数据集已保存: {GENERATED_DATASET_PATH}")

    # 2. 构建两种 RAG 查询引擎
    # 2.1 句子窗口检索
    print("切分句子窗口节点（CPU 操作）...")
    sentence_parser = SentenceWindowNodeParser.from_defaults(
        window_size=3,
        window_metadata_key="window",
        original_text_metadata_key="original_text",
    )
    sentence_nodes = sentence_parser.get_nodes_from_documents(documents)
    print(f"句子窗口节点: {len(sentence_nodes)} 个")
    embed_nodes_with_progress(sentence_nodes, Settings.embed_model, desc="句子窗口向量化")

    with tqdm(total=1, desc="构建句子窗口索引", unit="步") as pbar:
        sentence_index = VectorStoreIndex(sentence_nodes, embed_model=Settings.embed_model)
        pbar.update(1)

    sentence_query_engine = sentence_index.as_query_engine(
        similarity_top_k=2,
        node_postprocessors=[MetadataReplacementPostProcessor(target_metadata_key="window")],
    )

    # 2.2 常规分块检索（基准）
    print("切分常规分块节点（CPU 操作）...")
    base_parser = SentenceSplitter(chunk_size=512)
    base_nodes = base_parser.get_nodes_from_documents(documents)
    print(f"常规分块节点: {len(base_nodes)} 个")
    embed_nodes_with_progress(base_nodes, Settings.embed_model, desc="常规分块向量化")

    with tqdm(total=1, desc="构建常规分块索引", unit="步") as pbar:
        base_index = VectorStoreIndex(base_nodes, embed_model=Settings.embed_model)
        pbar.update(1)

    base_query_engine = base_index.as_query_engine(similarity_top_k=2)

    # 3. 响应评估器
    faithfulness_evaluator = FaithfulnessEvaluator(llm=Settings.llm)
    relevancy_evaluator = RelevancyEvaluator(llm=Settings.llm)
    evaluators = {"faithfulness": faithfulness_evaluator, "relevancy": relevancy_evaluator}

    # QueryResponseDataset.queries 在部分版本是 dict，统一成 list
    queries = response_eval_dataset.queries
    if isinstance(queries, dict):
        queries = list(queries.values())

    # 数据集里混有生成器元文本（"Here are 10 diverse questions..."、"These questions test..."），
    # 它们不是真正的问题，评估它们既无意义又白白消耗 LLM 调用，这里直接过滤掉
    def _is_real_question(q: str) -> bool:
        s = (q or "").strip()
        if not s:
            return False
        meta_prefixes = ("Here are", "These questions", "This is a", "The following")
        if s.startswith(meta_prefixes):
            return False
        if s.endswith(":") and "**" not in s:
            return False
        return True

    raw_count = len(queries)
    queries = [q for q in queries if _is_real_question(q)]
    print(f"评估问题数: {len(queries)}（原始 {raw_count} 条，已过滤生成器元文本）")

    # 4. 执行响应评估对比（自实现并发，进度可见、单请求可超时）
    print("\n=== 评估句子窗口检索 ===")
    sentence_response_results = await evaluate_engine(
        "句子窗口", sentence_query_engine, queries, evaluators
    )

    print("\n=== 评估常规分块检索 ===")
    base_response_results = await evaluate_engine(
        "常规分块", base_query_engine, queries, evaluators
    )

    # 5. 分析并打印对比结果
    print("\n" + "=" * 60)
    print("响应评估结果对比")
    print("=" * 60)

    def calc_response_score(results, metric):
        """通过率（passing 比例）。"""
        bucket = (results or {}).get(metric) or {}
        if not bucket:
            return 0.0
        return sum(1 for r in bucket.values() if r.passing) / len(bucket)

    def mean_response_score(results, metric):
        """平均 score，比二元通过率更能拉开差距。"""
        bucket = (results or {}).get(metric) or {}
        scores = [float(r.score) for r in bucket.values() if r.score is not None]
        return sum(scores) / len(scores) if scores else 0.0

    sentence_faith = calc_response_score(sentence_response_results, "faithfulness")
    sentence_rel = calc_response_score(sentence_response_results, "relevancy")
    base_faith = calc_response_score(base_response_results, "faithfulness")
    base_rel = calc_response_score(base_response_results, "relevancy")

    print("\n句子窗口检索:")
    print(f"  忠实度: {sentence_faith:.1%}（均分 {mean_response_score(sentence_response_results, 'faithfulness'):.3f}）")
    print(f"  相关性: {sentence_rel:.1%}（均分 {mean_response_score(sentence_response_results, 'relevancy'):.3f}）")
    print("\n常规分块检索:")
    print(f"  忠实度: {base_faith:.1%}（均分 {mean_response_score(base_response_results, 'faithfulness'):.3f}）")
    print(f"  相关性: {base_rel:.1%}（均分 {mean_response_score(base_response_results, 'relevancy'):.3f}）")

    # 逐条差异：同一问题下两套检索的判定是否不同，最能说明"差异出在哪"
    print("\n--- 逐条差异（两套检索判定不一致的问题）---")
    diff_count = 0
    for metric in ("faithfulness", "relevancy"):
        a = sentence_response_results.get(metric) or {}
        b = base_response_results.get(metric) or {}
        common = sorted(set(a) & set(b))
        diffs = [q for q in common if bool(a[q].passing) != bool(b[q].passing)]
        diff_count += len(diffs)
        print(f"[{metric}] 共对比 {len(common)} 条，判定不一致 {len(diffs)} 条")
        for q in diffs:
            print(f"  - 句子窗口={'PASS' if a[q].passing else 'FAIL'} / 常规分块={'PASS' if b[q].passing else 'FAIL'} | {q[:80]}")

    if diff_count == 0:
        print("\n⚠️ 两套检索在全部问题上判定完全一致：说明这套评估无法区分两者差异，")
        print("   问题不在检索策略，而在评估设计（问题类型/指标粒度/样本量）。")
    elif sentence_faith > base_faith and sentence_rel > base_rel:
        print("\n✅ 句子窗口检索在两个维度上都优于常规分块检索")
    elif sentence_faith > base_faith or sentence_rel > base_rel:
        print("\n⚖️  句子窗口检索在某些维度上有优势")
    else:
        print("\n❌ 句子窗口检索未显示明显优势")

    # 6. 评估明细落盘（output/report）
    # 不用 get_results_df：不同版本签名不一致（metric_keys 位置/关键字差异），直接构造 DataFrame
    try:
        import pandas as pd

        rows = []
        for engine_name, res in (
            ("sentence_window", sentence_response_results),
            ("base_chunk", base_response_results),
        ):
            for metric in ("faithfulness", "relevancy"):
                for query, r in (res.get(metric) or {}).items():
                    rows.append({
                        "engine": engine_name,
                        "metric": metric,
                        "query": query,
                        "passing": bool(r.passing),
                        "score": float(r.score) if r.score is not None else None,
                        "feedback": (r.feedback or "")[:300],
                    })
        df = pd.DataFrame(rows)
        csv_path = os.path.join(REPORT_DIR, "c6_response_eval_results.csv")
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")
        print(f"\n评估明细已保存: {csv_path}（{len(df)} 行）")
    except Exception as exc:  # noqa: BLE001 - 报告落盘失败不影响主结果
        print(f"\n[提示] 评估明细保存失败（不影响上面的结果）: {exc}")


if __name__ == "__main__":
    asyncio.run(main())
