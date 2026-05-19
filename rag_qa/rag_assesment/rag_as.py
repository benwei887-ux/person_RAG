# -*-coding:utf-8-*-
import json
import os

import pandas as pd
from datasets import Dataset
from dotenv import find_dotenv, load_dotenv
from langchain_community.chat_models import ChatOllama
from langchain_community.embeddings import OllamaEmbeddings
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas import evaluate
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)

load_dotenv(find_dotenv())
json_list = ["rag_evaluate_data_rewrite_off_rerank_off.json","rag_evaluate_data_rerank_off.json", "rag_evaluate_data_rerank_off.json", "rag_evaluate_data.json"]




def evaluate(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"data--》{len(data)}")

    eval_data = {
        "question": [item["question"] for item in data],
        "answer": [item["answer"] for item in data],
        "contexts": [item["context"] for item in data],
        "ground_truth": [item["ground_truth"] for item in data],
    }

    dataset = Dataset.from_dict(eval_data)
    print(f"dataset--》{dataset}")

    # llm = ChatOpenAI(model="gpt-4", openai_api_key=os.environ["OPENAI_API_KEY"])
    # embeddings = OpenAIEmbeddings(openai_api_key=os.environ["OPENAI_API_KEY"])

    llm = ChatOllama(model="qwen2.5:7b", base_url="http://localhost:11434")
    embeddings = OllamaEmbeddings(model="mxbai-embed-large", base_url="http://localhost:11434")

    result = evaluate(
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

    print("RAGAS评估结果：")
    print(result)



if __name__ == "__main__":
    for json_path in json_list:
        evaluate(json_path)