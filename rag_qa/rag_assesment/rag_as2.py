# -*-coding:utf-8-*-
import json
import os

import pandas as pd
from datasets import Dataset
from dotenv import find_dotenv, load_dotenv
from langchain_community.chat_models import ChatOllama
from langchain_community.embeddings import OllamaEmbeddings
from ragas import evaluate as ragas_evaluate
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)

load_dotenv(find_dotenv())

experiment_files = [
    ("无改写无重排序", "rag_evaluate_data_rewrite_off_rerank_off.json"),
    ("有改写无重排序", "rag_evaluate_data_rerank_off.json"),
    ("无改写有重排序", "rag_evaluate_data_rewrite_off.json"),
    ("有改写有重排序", "rag_evaluate_data.json"),
]


def run_eval(json_path, experiment_name):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    eval_data = {
        "question": [item["question"] for item in data],
        "answer": [item["answer"] for item in data],
        "contexts": [item["context"] for item in data],
        "ground_truth": [item["ground_truth"] for item in data],
    }

    dataset = Dataset.from_dict(eval_data)

    llm = ChatOllama(model="qwen2.5:7b", base_url="http://localhost:11434")
    embeddings = OllamaEmbeddings(model="mxbai-embed-large", base_url="http://localhost:11434")

    result = ragas_evaluate(
        dataset=dataset,
        metrics=[
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        ],
        llm=llm,
        embeddings=embeddings,
    )

    print(f"{experiment_name} 评估结果：")
    print(result)

    return {
        "实验方案": experiment_name,
        "faithfulness": result["faithfulness"],
        "answer_relevancy": result["answer_relevancy"],
        "context_precision": result["context_precision"],
        "context_recall": result["context_recall"],
    }


if __name__ == "__main__":
    all_results = []

    for experiment_name, json_path in experiment_files:
        row = run_eval(json_path, experiment_name)
        all_results.append(row)

    df = pd.DataFrame(all_results)
    df.to_csv("output.csv", index=False, encoding="utf-8-sig")

    print("结果已写入 output.csv")

    # 方案, faithfulness, answer_relevancy, context_precision, context_recall
    # 有改写有重排序, 0.8796, 0.7948, 0.9000, 0.9833
    # 无改写有重排序, 0.8504, 0.7777, 1.0000, 0.9333
    # 有改写无重排序, 0.8294, 0.7287, 0.9470, 0.9500
    # 无改写无重排序, 0.9046, 0.7944, 1.0000, 0.9730