"""
Agentic RAG 核心实现 —— 基于 LangGraph 的自主检索Agent

核心架构：
    analyze_query → retrieve → critique → refine_query → retrieve (循环)
                                            ↓
                                        generate → END

与传统RAG的关键区别：
1. Agent 自主分析问题、制定检索计划
2. Agent 对检索结果进行质量评估（而非盲目使用）
3. Agent 基于失败反馈有针对性地改写查询
4. 多轮检索结果被累积和整合
"""

from typing import TypedDict, List, Annotated, Literal, Any
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage
from tqdm.auto import tqdm
import operator
import json
import re

# ============================================================
# Agent 状态定义
# ============================================================
class AgentState(TypedDict):
    """
    Agentic RAG Agent 的状态定义。

    与传统RAG的"一次性输入输出"不同，这里的 state 会在多轮检索中
    持续更新，记录每一步的决策、结果和评估。这是 Agentic RAG 能够
    进行"反思"和"迭代"的基础。
    """

    # 原始用户问题（保持不变）
    original_query: str

    # 当前检索查询（可能在 refine 阶段被改写）
    current_query: str

    # 对话/推理历史
    messages: Annotated[List, operator.add]

    # 检索历史：记录每一轮的查询、工具、结果、评估
    retrieval_history: List[dict]

    # 当前已收集的所有文档内容（去重合并）
    collected_docs: List[str]

    # 已见文档的hash，用于去重
    seen_doc_hashes: List[str]

    # 当前检索轮次
    iteration: int

    # 最大检索轮次（防止无限循环）
    max_iterations: int

    # 质量评估结果
    critique_result: dict

    # 推荐的检索工具列表
    recommended_tools: List[str]

    # 最终答案
    final_answer: str

# ============================================================
# AgenticRAG 类
# ============================================================
class AgenticRAG:
    """
    基于 LangGraph 的 Agentic RAG 实现。

    使用方式:
        from model_manager import build_langchain_llm
        llm = build_langchain_llm(temperature=0)   # .env 中的 Qwen，接口配置不回显
        agent = AgenticRAG(llm=llm, tools=[vector_search, web_search])
        result = agent.run("你的问题")
        print(result["answer"])
        print(result["trajectory"])  # 完整决策轨迹
    """

    def __init__(
        self,
        llm: Any,
        tools: List,
        max_iterations: int = 3,
        verbose: bool = True,
    ):
        """
        初始化 Agentic RAG。

        Args:
            llm: LLM 实例（用于推理、评估、生成）
            tools: Agent 可用的工具列表
            max_iterations: 最大检索轮次
            verbose: 是否打印详细日志
        """
        self.llm = llm
        self.tools = {tool.name: tool for tool in tools}
        self.max_iterations = max_iterations
        self.verbose = verbose
        self.graph = self._build_graph()

    def available_tool_names(self) -> List[str]:
        """返回本进程真实注册的工具名，vector_search 优先。

        规划阶段必须基于这个列表，否则 LLM 会推荐未注册的工具
        （例如没配 TAVILY_API_KEY 却推荐 web_search），导致检索轮次全部空转。
        """
        names = list(self.tools.keys())
        if not names:
            return []
        return sorted(names, key=lambda n: (n != "vector_search", n))

    # ----------------------------------------------------------
    # 图构建
    # ----------------------------------------------------------
    def _build_graph(self) -> StateGraph:
        """构建 LangGraph 状态图"""
        workflow = StateGraph(AgentState)

        # 添加节点
        workflow.add_node("analyze_query", self._analyze_query)
        workflow.add_node("retrieve", self._retrieve)
        workflow.add_node("critique", self._critique)
        workflow.add_node("refine_query", self._refine_query)
        workflow.add_node("generate", self._generate)

        # 设置入口
        workflow.set_entry_point("analyze_query")

        # 定义边
        workflow.add_edge("analyze_query", "retrieve")
        workflow.add_edge("retrieve", "critique")

        # 条件边：根据评估结果决定下一步
        workflow.add_conditional_edges(
            "critique",
            self._should_continue,
            {
                "refine": "refine_query",
                "generate": "generate",
                # 达到轮次上限时停止继续检索，走已有生成节点（即使信息不够）
                "max_iter": "generate",
            },
        )

        workflow.add_edge("refine_query", "retrieve")
        workflow.add_edge("generate", END)

        return workflow.compile()

    # ----------------------------------------------------------
    # 节点1：查询分析
    # ----------------------------------------------------------
    def _analyze_query(self, state: AgentState) -> AgentState:
        """
        分析用户查询，制定检索策略。

        这是 Agentic RAG 区别于传统 RAG 的第一个关键步骤：
        - 传统 RAG 直接对原始查询进行检索
        - Agentic RAG 先分析问题类型、判断是否需要分解、选择初始检索策略
        """
        if self.verbose:
            print(f"\n{'─'*50}")
            print(f"[分析查询] 分析问题: {state['original_query'][:80]}...")

        # 只把「本进程真实注册的工具」放进提示词，避免规划出不存在的工具
        available_tools = self.available_tool_names()
        tools_hint = "、".join(available_tools)
        default_tool = (
            "vector_search"
            if ("vector_search" in available_tools or not available_tools)
            else available_tools[0]
        )

        analysis_prompt = f"""你是一个智能检索规划助手。分析以下用户问题并制定检索策略。

用户问题：{state['original_query']}

请判断：
1. 问题复杂度：simple（简单事实型）/ medium（需要一定推理）/ complex（多跳推理或需要多源信息）
2. 是否需要分解为子问题？如需，请列出子问题及其依赖关系
3. 推荐使用哪些检索工具？（当前实际可用: {tools_hint}；vector_search 检索本地知识库，web_search 检索公网。只能从可用列表中选择）
4. 初始检索查询应该是什么？（请优化措辞，使其更适合检索）

以 JSON 格式回复（只返回JSON，不要加markdown代码块标记）：
{{"complexity": "simple|medium|complex", "sub_queries": ["子问题1", "子问题2"], "dependencies": {{"子问题2": "子问题1"}}, "recommended_tools": ["{default_tool}"], "initial_query": "优化的初始检索查询"}}
"""
        response = self.llm.invoke([HumanMessage(content=analysis_prompt)])

        # 解析JSON（处理可能的markdown包裹）
        content = response.content.strip()
        if content.startswith("```"):
            content = re.sub(r"^```(?:json)?\s*", "", content)
            content = re.sub(r"\s*```$", "", content)

        try:
            plan = json.loads(content)
        except json.JSONDecodeError:
            if self.verbose:
                print(f"JSON解析失败，使用默认策略。原始回复: {content[:200]}")
            plan = {
                "complexity": "medium",
                "sub_queries": [state["original_query"]],
                "dependencies": {},
                "recommended_tools": [default_tool],
                "initial_query": state["original_query"],
            }

        # 校验规划结果结构：LLM 偶尔返回数组或字符串，统一兜底
        if not isinstance(plan, dict):
            if self.verbose:
                print(f"规划结果不是 JSON 对象，使用默认策略: {str(plan)[:120]}")
            plan = {
                "complexity": "medium",
                "sub_queries": [state["original_query"]],
                "dependencies": {},
                "recommended_tools": [default_tool],
                "initial_query": state["original_query"],
            }

        # 校验规划出的工具是否真实存在：不存在的直接剔除，全没了就退回可用工具
        raw_tools = plan.get("recommended_tools") or []
        if isinstance(raw_tools, str):
            raw_tools = [raw_tools]
        valid_tools = [t for t in raw_tools if t in self.tools]
        dropped = [t for t in raw_tools if t not in self.tools]
        if dropped and self.verbose:
            print(f"规划结果含未注册工具 {dropped}，已剔除（可用: {available_tools}）")
        if not valid_tools:
            valid_tools = available_tools[:1] or [default_tool]
            if self.verbose:
                print(f"[退回] 改用可用工具: {valid_tools}")

        if self.verbose:
            print(f"复杂度: {plan.get('complexity')}")
            print(f"子问题: {plan.get('sub_queries')}")
            print(f"推荐工具: {valid_tools}")
            print(f"初始查询: {plan.get('initial_query')}")

        state["current_query"] = plan.get("initial_query", state["original_query"])
        state["recommended_tools"] = valid_tools
        # 轨迹里记录"计划工具"和"实际执行工具"，方便排查路由问题
        plan["requested_tools"] = raw_tools
        plan["recommended_tools"] = valid_tools
        state["retrieval_history"] = [
            {"step": "planning", "plan": plan, "original_query": state["original_query"]}
        ]

        return state

    # ----------------------------------------------------------
    # 节点2：执行检索
    # ----------------------------------------------------------
    def _retrieve(self, state: AgentState) -> AgentState:
        """
        执行检索操作。

        Agent 使用当前查询调用推荐的工具进行检索。
        支持多工具并行调用，结果合并去重。
        """
        if self.verbose:
            print(f"\n{'─'*50}")
            print(f"[检索 Round {state['iteration'] + 1}] 查询: {state['current_query'][:80]}...")

        current_query = state["current_query"]
        retrieval_results = []

        tool_names = state.get("recommended_tools") or []
        # 兜底：规划阶段的工具全部不可用时，退回当前注册的可用工具，避免整轮空转
        usable = [t for t in tool_names if t in self.tools]
        if not usable:
            usable = self.available_tool_names()[:1]
            if self.verbose and usable:
                print(f"[退回] 推荐工具均不可用，改用 {usable}")
        tool_names = usable

        for tool_name in tqdm(
            tool_names,
            desc=f"检索 Round {state['iteration'] + 1}",
            unit="工具",
            disable=not self.verbose,
            leave=False,
        ):
            tool = self.tools.get(tool_name)
            if tool is None:
                if self.verbose:
                    print(f"工具 '{tool_name}' 不可用，跳过")
                continue

            try:
                if tool_name == "web_search":
                    result = tool.invoke({"query": current_query})
                else:
                    result = tool.invoke(current_query)

                retrieval_results.append(
                    {"tool": tool_name, "query": current_query, "result": result}
                )
                if self.verbose:
                    result_preview = str(result)[:150].replace("\n", " ")
                    print(f"{tool_name}: {result_preview}...")
            except Exception as e:
                retrieval_results.append(
                    {"tool": tool_name, "query": current_query, "error": str(e)}
                )
                if self.verbose:
                    print(f"{tool_name} 调用失败: {e}")

        # 记录检索历史
        state["retrieval_history"].append(
            {
                "step": f"retrieval_round_{state['iteration'] + 1}",
                "query": current_query,
                "results": retrieval_results,
            }
        )
        state["iteration"] += 1

        # 收集并去重文档（按单篇拆分，与 baseline 的"文档数"口径对齐）
        for r in retrieval_results:
            if "result" not in r or not r["result"]:
                continue
            for chunk in self._split_docs(str(r["result"])):
                doc_hash = self._doc_key(chunk)
                if doc_hash not in state["seen_doc_hashes"]:
                    state["seen_doc_hashes"].append(doc_hash)
                    state["collected_docs"].append(chunk)

        if self.verbose:
            print(f"本轮收集: {len([r for r in retrieval_results if 'result' in r])} 条结果")
            print(f"累计文档数: {len(state['collected_docs'])}")

        return state

    # 工具返回的多篇文档以 "[文档N]" 开头，用空行分隔
    _DOC_SPLIT_RE = re.compile(r"\n{2,}(?=\[文档\d+\])")
    # 文档头里的相似度分数每次查询都不同，不能算进去重键
    _SCORE_RE = re.compile(r"相关性:\s*[\d.]+\s*\|\s*")

    @classmethod
    def _doc_key(cls, text: str) -> str:
        """去重键：只按文档内容判断重复，剔除相似度分数等易变元信息。

        之前直接 hash 整段文本，而文本里带 "相关性: 0.5682"，
        同一篇文档换个查询分数就变，去重永远命中不了 →
        3 轮下来 15 条里只有 4 条真的不同。
        """
        return str(hash(cls._SCORE_RE.sub("", text).strip()))

    @classmethod
    def _split_docs(cls, text: str) -> List[str]:
        """把工具返回的拼接字符串拆成单篇文档。

        vector_search 一次返回 k 篇文档的拼接文本，如果整串当 1 条，
        "收集文档数"会和 baseline 的 5 篇不可比，对比表就失真了。
        """
        stripped = text.strip()
        if not stripped:
            return []
        # 明确表示"没检索到"的提示文案，不计入文档数
        if "未找到相关文档" in stripped and not cls._DOC_SPLIT_RE.search(stripped):
            return []
        parts = [p.strip() for p in cls._DOC_SPLIT_RE.split(stripped) if p.strip()]
        return parts or [stripped]

    # ----------------------------------------------------------
    # 节点3：检索质量评估
    # ----------------------------------------------------------
    def _critique(self, state: AgentState) -> AgentState:
        """
        评估检索质量 —— Agentic RAG 的核心能力。

        Agent 对刚获取的检索结果进行语义层面的质量评估：
        - 相关性：文档是否与问题相关？
        - 充分性：信息是否足够回答原问题？
        - 可靠性：信息来源是否可信？
        """
        if self.verbose:
            print(f"\n{'─'*50}")
            print(f"[质量评估] 第 {state['iteration']} 轮检索后评估")

        # 获取最近一轮的检索结果
        recent_results = state["collected_docs"][-5:]  # 只看最近的5条

        # 没有文档时评估必然 0 分：直接短路，省掉一次无意义的 LLM 调用
        if not recent_results:
            critique = {
                "is_sufficient": False,
                "relevance_score": 0,
                "sufficiency_score": 0,
                "missing_aspects": ["本轮无任何检索结果"],
                "failure_reason": "检索结果为空",
                "suggested_rewrite": "",
            }
            if self.verbose:
                print("相关性: 0/10（无文档，跳过 LLM 评估）")
                print("充分性: 0/10")
                print("是否充分: 否")
                print("失败原因: 检索结果为空")
            state["critique_result"] = critique
            state["retrieval_history"].append({"step": "critique", "critique": critique})
            return state

        # 提前拼好，避免在 f-string 表达式里嵌套引号（Python 3.10 不允许）
        docs_block = "\n".join(
            "[%d] %s..." % (i + 1, doc[:300]) for i, doc in enumerate(recent_results)
        )

        critique_prompt = f"""你是一个严格的检索质量评估助手。评估以下检索结果的质量。

━━━ 用户原始问题 ━━━
{state['original_query']}

━━━ 当前检索轮次 ━━━
第 {state['iteration']} / {state['max_iterations']} 轮

━━━ 最近检索到的文档 ━━━
{docs_block}

请逐项评估：
1. **相关性 (0-10)**：这些文档与原始问题的相关程度如何？
2. **充分性 (0-10)**：基于所有已收集的信息，能否完整回答原始问题？
3. **是否充分 (true/false)**：信息是否足够生成高质量答案？（严格判断）
4. **缺失维度**：如果不够，缺少哪些关键信息？（列出具体方面）
5. **失败原因**：如果不够，原因是什么？（词汇不匹配 / 查询太宽 / 查询太窄 / 角度偏差 / 信息源不对）
6. **建议改写**：如果需要重试，建议的改写查询是什么？

以 JSON 格式回复（只返回JSON，不要加markdown代码块标记）：
{{"relevance_score": 0-10, "sufficiency_score": 0-10, "is_sufficient": true/false, "missing_aspects": ["缺失1", "缺失2"], "failure_reason": "失败原因", "suggested_rewrite": "改写后的查询"}}
"""
        response = self.llm.invoke([HumanMessage(content=critique_prompt)])

        # 解析JSON
        content = response.content.strip()
        if content.startswith("```"):
            content = re.sub(r"^```(?:json)?\s*", "", content)
            content = re.sub(r"\s*```$", "", content)

        try:
            critique = json.loads(content)
        except json.JSONDecodeError:
            if self.verbose:
                print(f"JSON解析失败，默认认为信息充分。原始回复: {content[:200]}")
            critique = {
                "is_sufficient": True,
                "relevance_score": 7,
                "sufficiency_score": 7,
                "missing_aspects": [],
                "failure_reason": "",
                "suggested_rewrite": "",
            }

        if self.verbose:
            print(f"相关性: {critique.get('relevance_score')}/10")
            print(f"充分性: {critique.get('sufficiency_score')}/10")
            print(f"是否充分: {'是' if critique.get('is_sufficient') else '否'}")
            if not critique.get("is_sufficient"):
                print(f"缺失维度: {critique.get('missing_aspects')}")
                print(f"失败原因: {critique.get('failure_reason')}")

        state["critique_result"] = critique
        state["retrieval_history"].append({"step": "critique", "critique": critique})

        return state

    # ----------------------------------------------------------
    # 条件判断：决定下一步
    # ----------------------------------------------------------
    def _should_continue(
        self, state: AgentState
    ) -> Literal["refine", "generate", "max_iter"]:
        """
        根据评估结果决定 Agent 的下一步行动。

        决策逻辑:
        1. 达到最大轮次 → 强制生成（即使信息不够）
        2. 信息充分 → 生成答案
        3. 充足性分数 >= 7 → 生成答案（宽松阈值）
        4. 其他情况 → 改写查询重试
        """
        critique = state.get("critique_result", {})

        # 达到最大迭代次数
        if state["iteration"] >= state.get("max_iterations", 3):
            if self.verbose:
                print(f"\n达到最大迭代次数 ({state['max_iterations']})，强制生成答案")
            return "max_iter"

        # 信息充分
        if critique.get("is_sufficient", False):
            if self.verbose:
                print("\n信息充分，进入生成阶段")
            return "generate"

        # 充分性分数高
        if critique.get("sufficiency_score", 0) >= 7:
            if self.verbose:
                print(f"\n充分性分数达标 ({critique.get('sufficiency_score')}/10)，进入生成阶段")
            return "generate"

        # 需要改写重试
        if self.verbose:
            print("\n信息不足，进入查询改写阶段")
        return "refine"

    # ----------------------------------------------------------
    # 节点4：改写查询
    # ----------------------------------------------------------
    def _refine_query(self, state: AgentState) -> AgentState:
        """
        基于检索失败反馈，有针对性地改写查询。

        与第4章查询改写的区别：
        - 第4章的改写是"盲猜"式（固定的变体生成策略）
        - 这里的改写是"诊断"式（根据critique的失败原因针对性地改）
        """
        if self.verbose:
            print(f"\n{'─'*50}")
            print("[查询改写] 基于失败反馈优化查询")

        critique = state.get("critique_result", {})
        failure_reason = critique.get("failure_reason", "信息不足")
        suggested = critique.get("suggested_rewrite", "")

        # 如果LLM已给出改写建议，优先使用
        if suggested and suggested != state["current_query"]:
            new_query = suggested
            if self.verbose:
                print(f"使用评估阶段建议的改写: {new_query[:80]}...")
        else:
            # 否则让LLM基于失败原因生成改写
            refine_prompt = f"""你需要改进一个检索查询。原查询检索效果不佳。

原始查询：{state['current_query']}
失败原因：{failure_reason}

改进策略参考：
- 词汇不匹配 → 使用同义词、相关术语、领域惯用表述
- 查询太宽 → 增加时间范围、具体实体名、限定条件
- 查询太窄 → 减少限定条件、使用更通用的表述
- 角度偏差 → 调整查询的关键词侧重（从"是什么"改为"为什么/怎么做"等）
- 信息源不对 → 明确需要的文档类型或来源

请生成一个新的查询。只返回查询文本，不要加引号或解释。"""
            response = self.llm.invoke([HumanMessage(content=refine_prompt)])
            new_query = response.content.strip().strip('"').strip("'")

        if self.verbose:
            print(f"{state['current_query'][:60]}...")
            print(f"-> {new_query[:80]}...")

        state["retrieval_history"].append(
            {
                "step": "refine",
                "original_query": state["current_query"],
                "failure_reason": failure_reason,
                "refined_query": new_query,
            }
        )

        state["current_query"] = new_query
        return state

    # ----------------------------------------------------------
    # 节点5：生成答案
    # ----------------------------------------------------------
    def _generate(self, state: AgentState) -> AgentState:
        """
        基于所有收集的信息生成最终答案。

        Agent 整合多轮检索的全部结果，生成连贯、完整、有引用的答案。
        如果信息不足（达到最大轮次后仍不够），会诚实告知。
        """
        if self.verbose:
            print(f"\n{'─'*50}")
            print(f"[生成答案] 基于 {len(state['collected_docs'])} 条文档生成答案")

        is_forced = state["iteration"] >= state.get("max_iterations", 3) and not state.get(
            "critique_result", {}
        ).get("is_sufficient", False)

        # 单独算好，避免在 f-string 表达式里写引号/反斜杠（Python 3.10 不允许）
        empty_doc_hint = (
            "5. 本轮检索结果为空：只能回答『未能检索到相关资料』，严禁使用你自身的知识补充答案"
            if not state["collected_docs"]
            else ""
        )
        forced_hint = "- 注意：已达到最大检索轮次，以下信息可能不完整" if is_forced else ""
        docs_block = "\n".join(
            "--- 文档 %d ---\n%s" % (i + 1, doc)
            for i, doc in enumerate(state["collected_docs"])
        )

        generate_prompt = f"""你是一个严谨的智能问答助手。请基于以下检索到的信息回答用户问题。

━━━ 用户问题 ━━━
{state['original_query']}

━━━ 检索到的信息 ━━━
{docs_block}

━━━ 检索过程 ━━━
- 检索轮次: {state['iteration']}
- 最后一轮评估充分性: {state.get('critique_result', {}).get('sufficiency_score', 'N/A')}/10
{forced_hint}

请回答：
1. 给出完整、准确的答案
2. 如果某些信息不确定或可能不完整，请明确指出
3. 如果适用，标注信息来源（引用文档编号）
4. 如果信息确实不足以完全回答问题，诚实说明，不要编造
{empty_doc_hint}
"""
        response = self.llm.invoke([HumanMessage(content=generate_prompt)])

        state["final_answer"] = response.content
        state["retrieval_history"].append(
            {"step": "generate", "answer": response.content}
        )

        if self.verbose:
            print(f"答案长度: {len(response.content)} 字符")

        return state

    # ----------------------------------------------------------
    # 公共接口
    # ----------------------------------------------------------
    def run(self, query: str) -> dict:
        """
        运行 Agentic RAG pipeline。

        Args:
            query: 用户问题

        Returns:
            {
                "answer": str,           # 最终答案
                "trajectory": List[dict], # 完整决策轨迹
                "iterations": int,       # 检索轮次
                "collected_docs_count": int, # 收集的文档数
            }
        """
        if self.verbose:
            print(f"\n{'='*60}")
            print("Agentic RAG 启动")
            print(f"用户问题: {query}")
            print(f"{'='*60}")

        initial_state = AgentState(
            original_query=query,
            current_query="",
            messages=[],
            retrieval_history=[],
            collected_docs=[],
            seen_doc_hashes=[],
            iteration=0,
            max_iterations=self.max_iterations,
            critique_result={},
            recommended_tools=[],
            final_answer="",
        )

        result = self.graph.invoke(initial_state)

        if self.verbose:
            print(f"\n{'='*60}")
            print("Agentic RAG 完成")
            print(f"总轮次: {result['iteration']}")
            print(f"文档数: {len(result['collected_docs'])}")
            print(f"{'='*60}\n")

        return {
            "answer": result["final_answer"],
            "trajectory": result["retrieval_history"],
            "iterations": result["iteration"],
            "collected_docs_count": len(result["collected_docs"]),
        }

    def run_stream(self, query: str):
        """
        流式运行，逐步yield每个步骤的状态（用于UI展示）。
        """
        initial_state = AgentState(
            original_query=query,
            current_query="",
            messages=[],
            retrieval_history=[],
            collected_docs=[],
            seen_doc_hashes=[],
            iteration=0,
            max_iterations=self.max_iterations,
            critique_result={},
            recommended_tools=[],
            final_answer="",
        )

        for event in self.graph.stream(initial_state):
            yield event
