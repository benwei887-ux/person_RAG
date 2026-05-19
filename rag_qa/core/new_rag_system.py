'''
todo: 和之前的rag_system不一样的地方是：生成答案时，考虑了历史对话记录，以及我们大模型输出结果时stream流式输出结果
'''
# -*-coding:utf-8-*-
# core/rag_system.py 源码
import sys, os
# 导入 OpenAI 客户端，用于调用 DashScope API
import jieba
from openai import OpenAI
from rank_bm25 import BM25Okapi
# 获取当前文件所在目录的绝对路径
current_dir = os.path.dirname(os.path.abspath(__file__))
# print(f'current_dir--》{current_dir}')
# 获取core文件所在的目录的绝对路径
rag_qa_path = os.path.dirname(current_dir)
# print(f'rag_qa_path--》{rag_qa_path}')
sys.path.insert(0, rag_qa_path)
# 获取根目录文件所在的绝对位置
project_root = os.path.dirname(rag_qa_path)
sys.path.insert(0, project_root)
from prompts import RAGPrompts
#   导入 time 模块，用于计算时间
import time
from base import logger, Config
from context_quality import ContextQualityJudge
from question_intent import (
    ROLE_CAPABILITY,
    ROLE_FACT,
    ROLE_IDENTITY,
    build_role_enhanced_query,
    classify_role_question_intent,
)
from query_classifier import QueryClassifier  # 导入查询分类器
from strategy_selector import StrategySelector  # 导入策略选择器
from vector_store import VectorStore  # 导入向量数据库对象

conf = Config()


#   定义 RAGSystem 类，封装 RAG 系统的核心逻辑
class RAGSystem:
    #   初始化方法，设置 RAG 系统的基本参数
    def __init__(self, vector_store, llm):
        #   设置向量数据库对象
        self.vector_store = vector_store
        #   设置大语言模型调用函数
        self.llm = llm
        #   获取 RAG 提示模板
        self.rag_prompt = RAGPrompts.rag_prompt()
        self.general_chat_prompt = RAGPrompts.general_chat_prompt()
        self.role_fallback_chat_prompt = RAGPrompts.role_fallback_chat_prompt()
        self.role_meta_prompt = RAGPrompts.role_meta_prompt()
        #   初始化查询分类器
        classifier_path = os.path.join(rag_qa_path, 'core', 'bert_query_classifier')
        self.query_classifier = QueryClassifier(model_path=classifier_path)
        #   初始化策略选择器
        self.strategy_selector = StrategySelector()
        self.context_quality_judge = ContextQualityJudge(llm=self.llm, config=conf, logger=logger)
        #   定义方法，生成答案

    @classmethod
    def _tokenize_for_bm25(cls, text):
        return [token.strip() for token in jieba.lcut_for_search(text or "") if token.strip()]

    @classmethod
    def _history_bm25_score(cls, current_query, history_item):
        question = history_item.get("question", "")
        answer = history_item.get("answer", "")
        corpus = cls._tokenize_for_bm25(f"{question} {answer[:200]}")
        query_tokens = cls._tokenize_for_bm25(current_query)
        if not corpus or not query_tokens:
            return 0.0
        return BM25Okapi([corpus]).get_scores(query_tokens)[0]

    def _build_history_context(self, history, current_query=None, source_filter=None):
        if isinstance(history, str):
            return history.strip()
        if history is None or not isinstance(history, list):
            if history is not None and not isinstance(history, list):
                logger.warning(f'无效的历史格式：{type(history)},忽略历史')
            return ''

        trimmed_history = history[-2:] if history else []
        if source_filter and current_query and history:
            candidates = history[-5:]
            bm25_threshold = 1.0
            scored_candidates = [
                (self._history_bm25_score(current_query, item), item)
                for item in candidates
            ]
            scored_candidates.sort(key=lambda item: item[0], reverse=True)
            best_score, best_item = scored_candidates[0]
            if best_score >= bm25_threshold:
                trimmed_history = [best_item]
                logger.info(
                    "source_filter relevant history selected by bm25 %.3f from %d candidates (question=%r)",
                    best_score,
                    len(candidates),
                    best_item.get("question", ""),
                )
            else:
                trimmed_history = []
                logger.info(
                    "source_filter relevant history skipped; bm25 %.3f below %.2f from %d candidates",
                    best_score,
                    bm25_threshold,
                    len(candidates),
                )

        if not trimmed_history:
            return ''

        history_context = "\n".join([f"Q:{h['question']}\nA:{h['answer']}" for h in trimmed_history])
        logger.info(f'使用对话历史：{history_context[:50]}')
        return history_context

    def _collect_llm_text(self, prompt):


        output = self.llm(prompt)
    # 调用大语言模型处理输入提示
        if isinstance(output, str):
            # 如果输出是字符串类型
            return output.strip()  # 直接去除首尾空白字符并返回

        chunks = []  # 用于存储文本块的列表
        for token in output:  # 遍历输出中的每个token
            if token:  # 如果token不为空
                chunks.append(str(token))  # 将token转换为字符串并添加到列表
        return "".join(chunks).strip()  # 将所有文本块拼接并去除首尾空白字符

    def _select_retrieval_strategy(self, query, enable_query_rewrite=True):
        if not enable_query_rewrite:
            return "直接检索"

        rewrite_strategies = {"回溯问题检索", "子查询检索", "假设问题检索"}
        strategy = self.strategy_selector.select_strategy(query)
        if strategy not in rewrite_strategies:
            logger.info(
                f"查询改写开启，但策略选择器返回 '{strategy}'，为保证改写链路生效，回退到子查询检索"
            )
            strategy = "子查询检索"
        return strategy

    def _generate_general_answer(self, query, history_context, source_filter=None):
    # '''
    # 生成通用回答的方法
    # 参数:
    #     query: 用户查询内容
    #     history_context: 历史对话上下文
    #     source_filter: 可选参数，用于指定知识源过滤器
    # 如果指定了source_filter但未检索到有效上下文，则记录日志并回退到通用回答
    # 如果没有指定source_filter，则直接记录日志并调用LLM生成回答
    # '''
        if source_filter:
            logger.info(f"角色知识库 '{source_filter}' 未检索到有效上下文，回退到通用回答")  # 记录回退到通用回答的日志
        else:
            logger.info("查询为通用知识，直接调用 LLM")  # 记录直接调用LLM的日志

        if source_filter:
            subject_name = RAGPrompts.get_subject_display_name(source_filter)
            role_system_prompt = RAGPrompts.get_role_system_prompt(source_filter)
            prompt_input = self.role_fallback_chat_prompt.format(
                role_system_prompt=role_system_prompt,
                subject_name=subject_name,
                history=history_context,
                question=query,
            )
        else:
            # 构建提示输入，将历史上下文和用户查询格式化到通用聊天提示模板中
            prompt_input = self.general_chat_prompt.format(
                history=history_context,
                question=query,
            )
    # 调用LLM模型生成回答，并逐个产出token
        for token in self.llm(prompt_input):
            yield token

    def _generate_role_meta_answer(self, query, source_filter):
        role_system_prompt = RAGPrompts.get_role_system_prompt(source_filter)
        prompt_input = self.role_meta_prompt.format(
            role_system_prompt=role_system_prompt,
            question=query,
        )
        for token in self.llm(prompt_input):
            yield token

    #   定义类似私有方法，使用回溯问题进行检索
    def _retrieve_with_backtracking(self, query, source_filter, enable_rerank=True):
        logger.info(f"使用回溯问题策略进行检索 (查询: '{query}')")
        #   获取回溯问题生成的 Prompt 模板
        backtrack_prompt_template = RAGPrompts.backtracking_prompt()  # 使用 template 后缀区分
        try:
            #   调用大语言模型生成回溯问题
            simplified_query = self._collect_llm_text(backtrack_prompt_template.format(query=query))
            logger.info(f"生成的回溯问题: '{simplified_query}'")
            #   使用回溯问题进行检索，并返回检索结果
            return self.vector_store.hybrid_search_with_rerank(
                simplified_query,
                k=conf.DOC_RETRIEVE_TOP_K,
                source_filter=source_filter,
                enable_rerank=enable_rerank,  # 使用 K
            )
        except Exception as e:
            logger.error(f"回溯问题策略执行失败: {e}")
            return []

    #   定义类似私有方法，使用子查询进行检索（注意讲义中没有加source_filter参数，这里补齐了）
    def _retrieve_with_subqueries(self, query, source_filter, enable_rerank=True):
        logger.info(f"使用子查询策略进行检索 (查询: '{query}')")
        #   获取子查询生成的 Prompt 模板
        subquery_prompt_template = RAGPrompts.subquery_prompt()  # 使用 template 后缀区分
        try:
            #   调用大语言模型生成子查询列表
            subqueries_text = self._collect_llm_text(subquery_prompt_template.format(query=query))
            # print(f'subqueries_text--》{subqueries_text}')
            subqueries = [q.strip() for q in subqueries_text.split("\n") if q.strip()]
            logger.info(f"生成的子查询: {subqueries}")
            if not subqueries:
                logger.warning("未能生成有效的子查询")
                return []
            #   初始化空列表，用于存储所有子查询的检索结果
            all_docs = []
            #   遍历每个子查询
            for sub_q in subqueries:
                #   使用子查询进行检索，并将结果添加到列表中
                #   这里对每个子查询都执行了 hybrid search + rerank，开销可能较大
                # 这里面的k是conf.CANDIDATE_M//2 onf.CANDIDATE_M是它的一半
                docs = self.vector_store.hybrid_search_with_rerank(
                    sub_q,
                    k=conf.CANDIDATE_M // 2,
                    source_filter=source_filter,
                    enable_rerank=enable_rerank,  # 使用 K
                )
                all_docs.extend(docs)
                logger.info(f"子查询 '{sub_q}' 检索到 {len(docs)} 个文档")
            # print(f'all_docs-->{len(all_docs)}')
            # print(f'all_docs[0]-->{all_docs[0]}')
            #   对所有检索结果进行去重 (基于对象内存地址，如果 Document 内容相同但对象不同则无法去重)
            #   更可靠的去重方式是基于文档内容或 ID
            unique_docs_dict = {doc.page_content: doc for doc in all_docs}  # 基于内容去重
            unique_docs = list(unique_docs_dict.values())

            logger.info(f"所有子查询共检索到 {len(all_docs)} 个文档, 去重后剩 {len(unique_docs)} 个")
            return unique_docs  # 返回所有唯一文档，让 retrieve_and_merge 处理数量
        except Exception as e:
            logger.error(f'子查询存在错误：{e}')
            return []

    #   定义私有方法，使用假设文档进行检索（HyDE）
    def _retrieve_with_hyde(self, query, source_filter, enable_rerank=True):
        logger.info(f"使用 HyDE 策略进行检索 (查询: '{query}')")
        #   获取假设问题生成的 Prompt 模板
        hyde_prompt_template = RAGPrompts.hyde_prompt()  # 使用 template 后缀区分
        #   调用大语言模型生成假设答案
        try:
            hypo_answer = self._collect_llm_text(hyde_prompt_template.format(query=query))
            logger.info(f"HyDE 生成的假设答案: '{hypo_answer}'")
            #   使用假设答案进行检索，并返回检索结果
            return self.vector_store.hybrid_search_with_rerank(
                hypo_answer,
                k=conf.DOC_RETRIEVE_TOP_K,
                source_filter=source_filter,
                enable_rerank=enable_rerank,  # 使用 K 而非 M
            )
        except Exception as e:
            logger.error(f"HyDE 策略执行失败: {e}")
            return []

    def retrieve_and_merge(
        self,
        query,
        source_filter=None,
        strategy=None,
        enable_query_rewrite=True,
        enable_rerank=True,
    ):
        #   如果未指定检索策略，则使用策略选择器选择
        if not strategy:
            strategy = self._select_retrieval_strategy(
                query,
                enable_query_rewrite=enable_query_rewrite,
            )
        # 根据检索策略选择不同的检索方式
        ranked_chunks = []  # 初始化
        if strategy == "回溯问题检索":
            ranked_chunks = self._retrieve_with_backtracking(
                query, source_filter, enable_rerank=enable_rerank
            )
        elif strategy == '子查询检索':
            ranked_chunks = self._retrieve_with_subqueries(
                query, source_filter, enable_rerank=enable_rerank
            )
        elif strategy == "假设问题检索":
            ranked_chunks = self._retrieve_with_hyde(
                query, source_filter, enable_rerank=enable_rerank
            )
        else:
            # 直接检索：
            logger.info(f"使用直接检索策略 (查询: '{query}')")
            ranked_chunks = self.vector_store.hybrid_search_with_rerank(
                query,
                k=conf.RETRIEVAL_K,
                source_filter=source_filter,
                enable_rerank=enable_rerank,
            )  # 注意 hybrid_search_with_rerank 返回的是 rerank 后的父文档
            # print(f'ranked_chunks--》{ranked_chunks}')

        logger.info(f"策略 '{strategy}' 检索到 {len(ranked_chunks)} 个候选文档 (可能已是父文档)")
        final_context_docs = ranked_chunks[:conf.CANDIDATE_M]
        logger.info(f"最终选取 {len(final_context_docs)} 个文档作为上下文")
        return final_context_docs

    def generate_answer(
        self,
        query,
        source_filter=None,
        history=None,
        enable_query_rewrite=True,
        enable_rerank=True,
    ):
        #   记录查询开始时间
        start_time = time.time()
        logger.info(f"开始处理查询: '{query}', 学科过滤: {source_filter}")
        #   判断查询类型
        classify_start = time.time()
        query_category = self.query_classifier.predict_category(query)
        classify_elapsed = time.time() - classify_start
        logger.info(f"查询分类结果：{query_category} (查询: '{query}')")
        logger.info(
            "query classification done in %.2fs (query=%r, category=%s)",
            classify_elapsed,
            query,
            query_category,
        )
        if source_filter or query_category != "通用知识":
            history_context = self._build_history_context(
                history,
                current_query=query,
                source_filter=source_filter,
            )
        else:
            history_context = ""
            logger.info("查询为通用知识，跳过历史上下文")
        if isinstance(history, str):
            history_context = history.strip()
        role_intent = None
        if source_filter:
            role_intent = classify_role_question_intent(query, source_filter)
            logger.info(
                "role_question_intent intent=%s query=%r source_filter=%r",
                role_intent,
                query,
                source_filter,
            )
            if role_intent in {ROLE_IDENTITY, ROLE_CAPABILITY}:
                logger.info(
                    "role_meta_bypass_retrieval intent=%s query=%r source_filter=%r",
                    role_intent,
                    query,
                    source_filter,
                )
                try:
                    for token in self._generate_role_meta_answer(query, source_filter):
                        yield token
                    process_time = time.time() - start_time
                    logger.info(f'LLM查询处理完成（耗时：{process_time:.2f}s, 查询：{query})')
                except Exception as e:
                    logger.error(f'调用LLM失败:{e}')
                    yield f'抱歉，处理问题时出错，请你联系人工客服：{conf.CUSTOMER_SERVICE_PHONE}'
                return
        context_docs = []
        use_knowledge_base = False
        fallback_to_general_reason = ""

        if source_filter:
            logger.info(f"已选择角色知识库 '{source_filter}'，优先执行知识库检索")
            retrieval_query = build_role_enhanced_query(query, source_filter)
            logger.info(
                "role_enhanced_retrieval_query original=%r enhanced=%r source_filter=%r",
                query,
                retrieval_query,
                source_filter,
            )
            retrieve_start = time.time()
            context_docs = self.retrieve_and_merge(
                retrieval_query,
                source_filter=source_filter,
                enable_query_rewrite=enable_query_rewrite,
                enable_rerank=enable_rerank,
            )
            logger.info(
                "retrieve_and_merge done in %.2fs (query=%r, source_filter=%r, docs=%d)",
                time.time() - retrieve_start,
                query,
                source_filter,
                len(context_docs),
            )
            use_knowledge_base, fallback_to_general_reason = self.context_quality_judge.judge(
                query,
                context_docs,
                source_filter=source_filter,
            )
            logger.info(
                "context quality judged: enough=%s reason=%s docs=%d source_filter=%r query=%r",
                use_knowledge_base,
                fallback_to_general_reason,
                len(context_docs),
                source_filter,
                query,
            )
        elif query_category != "通用知识":
            logger.info("查询为专业咨询，执行 RAG 流程")
            retrieve_start = time.time()
            context_docs = self.retrieve_and_merge(
                query,
                source_filter=source_filter,
                enable_query_rewrite=enable_query_rewrite,
                enable_rerank=enable_rerank,
            )
            logger.info(
                "retrieve_and_merge done in %.2fs (query=%r, source_filter=%r, docs=%d)",
                time.time() - retrieve_start,
                query,
                source_filter,
                len(context_docs),
            )
            use_knowledge_base, fallback_to_general_reason = self.context_quality_judge.judge(
                query,
                context_docs,
                source_filter=source_filter,
            )
            logger.info(
                "context quality judged: enough=%s reason=%s docs=%d source_filter=%r query=%r",
                use_knowledge_base,
                fallback_to_general_reason,
                len(context_docs),
                source_filter,
                query,
            )

        try:
            if use_knowledge_base:
                context = "\n\n".join([(doc.page_content or "")[:2000] for doc in context_docs[: conf.DOC_RERANK_TOP_K]])
                logger.info(f"构建上下文完成，包含 {len(context_docs)} 个文档块")
                subject_name = RAGPrompts.get_subject_display_name(source_filter)
                role_system_prompt = RAGPrompts.get_role_system_prompt(source_filter)
                prompt_input = self.rag_prompt.format(
                    context=context,
                    question=query,
                    history=history_context,
                    phone=conf.CUSTOMER_SERVICE_PHONE,
                    subject_name=subject_name,
                    role_system_prompt=role_system_prompt,
                )
                for token in self.llm(prompt_input):
                    yield token
            else:
                if source_filter and role_intent == ROLE_FACT:
                    logger.info(
                        "role_fact_fallback_blocked query=%r source_filter=%r reason=%s docs=%d",
                        query,
                        source_filter,
                        fallback_to_general_reason,
                        len(context_docs),
                    )
                    yield "当前知识库未找到足够依据，无法确认该信息。"
                    process_time = time.time() - start_time
                    logger.info(f'LLM查询处理完成（耗时：{process_time:.2f}s, 查询：{query})')
                    return
                if source_filter and fallback_to_general_reason:
                    logger.info(
                        "rag_fallback_to_general query=%r source_filter=%r docs=%d reason=%s",
                        query,
                        source_filter,
                        len(context_docs),
                        fallback_to_general_reason,
                    )
                for token in self._generate_general_answer(query, history_context, source_filter=source_filter):
                    yield token

            process_time = time.time() - start_time
            logger.info(f'LLM查询处理完成（耗时：{process_time:.2f}s, 查询：{query})')
        except Exception as e:
            logger.error(f'调用LLM失败:{e}')
            yield f'抱歉，处理问题时出错，请你联系人工客服：{conf.CUSTOMER_SERVICE_PHONE}'

    def run_evaluation_case(
        self,
        question,
        source_filter=None,
        enable_query_rewrite=True,
        enable_rerank=True,
        history=None,
    ):
        start_time = time.time()
        history_context = self._build_history_context(
            history,
            current_query=question,
            source_filter=source_filter,
        )
        context_docs = []
        use_knowledge_base = False
        fallback_to_general_reason = ""
        strategy = "general_chat"
        retrieval_query = question

        role_intent = None
        if source_filter:
            role_intent = classify_role_question_intent(question, source_filter)
            logger.info(
                "role_question_intent intent=%s query=%r source_filter=%r",
                role_intent,
                question,
                source_filter,
            )
            if role_intent in {ROLE_IDENTITY, ROLE_CAPABILITY}:
                logger.info(
                    "role_meta_bypass_retrieval intent=%s query=%r source_filter=%r",
                    role_intent,
                    question,
                    source_filter,
                )
                prompt_input = self.role_meta_prompt.format(
                    role_system_prompt=RAGPrompts.get_role_system_prompt(source_filter),
                    question=question,
                )
                answer = self._collect_llm_text(prompt_input)
                return {
                    "answer": answer,
                    "contexts": [],
                    "latency_sec": time.time() - start_time,
                    "metadata": {
                        "strategy": "role_meta",
                        "used_knowledge_base": False,
                        "query_category": "role_meta",
                        "role_question_intent": role_intent,
                        "enable_query_rewrite": enable_query_rewrite,
                        "enable_rerank": enable_rerank,
                        "source_filter": source_filter,
                    },
                }

        query_category = self.query_classifier.predict_category(question)

        if source_filter or query_category != "通用知识":
            if source_filter:
                retrieval_query = build_role_enhanced_query(question, source_filter)
                logger.info(
                    "role_enhanced_retrieval_query original=%r enhanced=%r source_filter=%r",
                    question,
                    retrieval_query,
                    source_filter,
                )
            strategy = self._select_retrieval_strategy(
                retrieval_query,
                enable_query_rewrite=enable_query_rewrite,
            )
            context_docs = self.retrieve_and_merge(
                retrieval_query,
                source_filter=source_filter,
                strategy=strategy,
                enable_query_rewrite=enable_query_rewrite,
                enable_rerank=enable_rerank,
            )
            use_knowledge_base, fallback_to_general_reason = self.context_quality_judge.judge(
                question,
                context_docs,
                source_filter=source_filter,
            )

        if use_knowledge_base:
            context = "\n\n".join([getattr(doc, "page_content", "") for doc in context_docs])
            subject_name = RAGPrompts.get_subject_display_name(source_filter)
            role_system_prompt = RAGPrompts.get_role_system_prompt(source_filter)
            prompt_input = self.rag_prompt.format(
                context=context,
                question=question,
                history=history_context,
                phone=conf.CUSTOMER_SERVICE_PHONE,
                subject_name=subject_name,
                role_system_prompt=role_system_prompt,
            )
        else:
            if source_filter and role_intent == ROLE_FACT:
                logger.info(
                    "role_fact_fallback_blocked query=%r source_filter=%r reason=%s docs=%d",
                    question,
                    source_filter,
                    fallback_to_general_reason,
                    len(context_docs),
                )
                answer = "当前知识库未找到足够依据，无法确认该信息。"
                latency_sec = time.time() - start_time
                contexts = [getattr(doc, "page_content", "") for doc in context_docs]
                return {
                    "answer": answer,
                    "contexts": contexts,
                    "latency_sec": latency_sec,
                    "metadata": {
                        "strategy": strategy,
                        "used_knowledge_base": False,
                        "query_category": query_category,
                        "role_question_intent": role_intent,
                        "fallback_reason": fallback_to_general_reason,
                        "retrieval_query": retrieval_query,
                        "enable_query_rewrite": enable_query_rewrite,
                        "enable_rerank": enable_rerank,
                        "source_filter": source_filter,
                    },
                }
            elif source_filter:
                subject_name = RAGPrompts.get_subject_display_name(source_filter)
                role_system_prompt = RAGPrompts.get_role_system_prompt(source_filter)
                prompt_input = self.role_fallback_chat_prompt.format(
                    role_system_prompt=role_system_prompt,
                    subject_name=subject_name,
                    history=history_context,
                    question=question,
                )
            else:
                prompt_input = self.general_chat_prompt.format(
                    history=history_context,
                    question=question,
                )

        answer = self._collect_llm_text(prompt_input)
        latency_sec = time.time() - start_time
        contexts = [getattr(doc, "page_content", "") for doc in context_docs]

        return {
            "answer": answer,
            "contexts": contexts,
            "latency_sec": latency_sec,
            "metadata": {
                "strategy": strategy,
                "used_knowledge_base": use_knowledge_base,
                "query_category": query_category,
                "role_question_intent": role_intent,
                "fallback_reason": fallback_to_general_reason,
                "retrieval_query": retrieval_query,
                "enable_query_rewrite": enable_query_rewrite,
                "enable_rerank": enable_rerank,
                "source_filter": source_filter,
            },
        }


if __name__ == '__main__':
    vector_store = VectorStore()
    def call_dashscope(prompt):
        client = OpenAI(api_key= Config().DASHSCOPE_API_KEY,
                        base_url=Config().DASHSCOPE_BASE_URL)
        """调用DashScope API生成答案（流式输出）"""
        try:
            # 创建聊天完成请求，启用流式输出
            completion = client.chat.completions.create(
                model= Config().LLM_MODEL,  # 使用配置中的语言模型
                messages=[
                    {"role": "system", "content": "你是一个有用的助手。"},  # 系统提示
                    {"role": "user", "content": prompt},  # 用户输入的提示
                ],
                timeout=30,  # 设置 30 秒超时
                stream=True  # 启用流式输出
            )
            # 遍历流式输出的每个 chunk
            for chunk in completion:
                # print(f'chunk--》{chunk}')
                # print("*"*80)
                if chunk.choices and chunk.choices[0].delta.content:
                    #         # 获取当前 chunk 的内容
                    content = chunk.choices[0].delta.content
                    yield content
        except Exception as e:
            # 记录 API 调用失败的错误日志
            logger.error(f"LLM调用失败: {e}")
            # 返回错误信息
            return f"错误：LLM调用失败 - {e}"
    # print(llm(prompt="什么是AI"))
    rag_system = RAGSystem(vector_store, call_dashscope)
    answer = rag_system.generate_answer(query="AI学科的课程大纲内容有什么", source_filter="ai")
    for vlaue in answer:
        print(vlaue)
    # rag_system._retrieve_with_subqueries(query="AI和JAVA的区别是什么？", source_filter="ai")
    # result = rag_system._retrieve_with_hyde(query="AI课程的NLP的技术有哪些?",source_filter="ai")
    # print(result)
    # print(len(result))
