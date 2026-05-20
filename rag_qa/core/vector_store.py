# -*- coding:utf-8 -*-
import hashlib
import os
import sys
import time

import numpy as np
import torch.cuda
from huggingface_hub import snapshot_download
from langchain_core.documents import Document
from milvus_model.hybrid import BGEM3EmbeddingFunction
from pymilvus import AnnSearchRequest, DataType, MilvusClient, WeightedRanker
from sentence_transformers import CrossEncoder

current_dir = os.path.dirname(os.path.abspath(__file__))
rag_qa_path = os.path.dirname(current_dir)
core_path = os.path.join(rag_qa_path, 'core')
sys.path.insert(0, core_path)
sys.path.insert(0, rag_qa_path)
project_root = os.path.dirname(rag_qa_path)
sys.path.insert(0, project_root)

from base import Config, logger


conf = Config()


def ensure_model_downloaded(repo_id, local_path):
    required_files = [
        os.path.join(local_path, 'config.json'),
    ]
    weight_files = [
        os.path.join(local_path, 'model.safetensors'),
        os.path.join(local_path, 'pytorch_model.bin'),
    ]
    if all(os.path.isfile(path) for path in required_files) and any(os.path.isfile(path) for path in weight_files):
        return

    logger.info(f"本地模型不存在或不完整，开始下载: {repo_id} -> {local_path}")
    os.makedirs(local_path, exist_ok=True)
    snapshot_download(repo_id=repo_id, local_dir=local_path)
    logger.info(f"模型下载完成: {local_path}")


class VectorStore:
    def __init__(
        self,
        collection_name=conf.MILVUS_COLLECTION_NAME,
        host=conf.MILVUS_HOST,
        port=conf.MILVUS_PORT,
        database=conf.MILVUS_DATABASE_NAME,
    ):
        self.collection_name = collection_name
        self.host = host
        self.port = port
        self.database = database
        self.logger = logger
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.logger.info(f"使用设备: {self.device}")

        reranker_path = os.path.join(rag_qa_path, 'models', 'bge-reranker-large')
        ensure_model_downloaded('BAAI/bge-reranker-large', reranker_path)
        self.reranker = CrossEncoder(reranker_path, device=self.device)

        m3_path = os.path.join(rag_qa_path, 'models', 'bge-m3')
        ensure_model_downloaded('BAAI/bge-m3', m3_path)
        self.embedding_function = BGEM3EmbeddingFunction(
            model_name_or_path=m3_path,
            use_fp16=(self.device == 'cuda'),
            device=self.device,
        )
        self.dense_dim = self.embedding_function.dim['dense']
        self.client = MilvusClient(uri=f"http://{self.host}:{self.port}", db_name=self.database)
        self._create_or_load_collection()

    @staticmethod
    def _dense_vector_to_float32(vector):
        return np.asarray(vector, dtype=np.float32).tolist()

    def _create_or_load_collection(self):
        if not self.client.has_collection(self.collection_name):
            schema = self.client.create_schema(auto_id=False, enable_dynamic_field=True)
            schema.add_field(field_name='id', datatype=DataType.VARCHAR, is_primary=True, max_length=100)
            schema.add_field(field_name='text', datatype=DataType.VARCHAR, max_length=65535)
            schema.add_field(field_name='dense_vector', datatype=DataType.FLOAT_VECTOR, dim=self.dense_dim)
            schema.add_field(field_name='sparse_vector', datatype=DataType.SPARSE_FLOAT_VECTOR)
            schema.add_field(field_name='parent_id', datatype=DataType.VARCHAR, max_length=100)
            schema.add_field(field_name='parent_content', datatype=DataType.VARCHAR, max_length=65535)
            schema.add_field(field_name='source', datatype=DataType.VARCHAR, max_length=50)
            schema.add_field(field_name='timestamp', datatype=DataType.VARCHAR, max_length=50)

            index_params = self.client.prepare_index_params()
            index_params.add_index(
                field_name='dense_vector',
                index_name='dense_index',
                index_type='IVF_FLAT',
                metric_type='IP',
                params={'nlist': 128},
            )
            index_params.add_index(
                field_name='sparse_vector',
                index_name='sparse_index',
                index_type='SPARSE_INVERTED_INDEX',
                metric_type='IP',
                params={'drop_ratio_build': 0.2},
            )

            self.client.create_collection(
                collection_name=self.collection_name,
                schema=schema,
                index_params=index_params,
            )
            logger.info(f"已创建集合 {self.collection_name}")
        else:
            logger.info(f"已加载集合 {self.collection_name}")

        self.client.load_collection(self.collection_name)

    def add_documents(self, documents):
        texts = [doc.page_content for doc in documents]
        embeddings = self.embedding_function(texts)
        data = []

        for i, doc in enumerate(documents):
            text_hash = hashlib.md5(doc.page_content.encode('utf-8')).hexdigest()
            sparse_vector = {}
            row = embeddings['sparse'].getrow(i) if hasattr(embeddings['sparse'], 'getrow') else embeddings['sparse'][i]
            indices = row.indices if hasattr(row, 'indices') else row.nonzero()[0]
            values = row.data if hasattr(row, 'data') else row.data

            for idx, value in zip(indices, values):
                sparse_vector[idx] = value

            data.append(
                {
                    'id': text_hash,
                    'text': doc.page_content,
                    'dense_vector': self._dense_vector_to_float32(embeddings['dense'][i]),
                    'sparse_vector': sparse_vector,
                    'parent_id': doc.metadata['parent_id'],
                    'parent_content': doc.metadata['parent_content'],
                    'source': doc.metadata.get('source', 'unknown'),
                    'timestamp': doc.metadata.get('timestamp', 'unknown'),
                }
            )

        if data:
            self.client.upsert(collection_name=self.collection_name, data=data)
            logger.info(f"已插入或更新 {len(data)} 个文档")

    def delete_documents_by_source(self, source_filter):
        if not source_filter:
            return 0

        filter_expr = f"source == '{source_filter}'"

        try:
            query_result = self.client.query(
                collection_name=self.collection_name,
                filter=filter_expr,
                output_fields=['id'],
            )
        except TypeError:
            query_result = self.client.query(
                collection_name=self.collection_name,
                expr=filter_expr,
                output_fields=['id'],
            )

        ids = [item.get('id') for item in (query_result or []) if item.get('id')]
        if not ids:
            return 0

        try:
            self.client.delete(collection_name=self.collection_name, ids=ids)
        except TypeError:
            self.client.delete(collection_name=self.collection_name, pks=ids)

        logger.info(f"deleted {len(ids)} vector documents for source {source_filter}")
        return len(ids)

    def hybrid_search_with_rerank(
        self,
        query,
        k=conf.RETRIEVAL_K,
        source_filter=None,
        enable_rerank=True,
    ):
        search_start = time.time()
        embedding_start = time.time()
        query_embeddings = self.embedding_function([query])
        dense_query_vector = self._dense_vector_to_float32(query_embeddings['dense'][0])
        sparse_query_vector = {}

        row = query_embeddings['sparse'].getrow(0) if hasattr(query_embeddings['sparse'], 'getrow') else query_embeddings['sparse'][0]
        indices = row.indices if hasattr(row, 'indices') else row.nonzero()[0]
        values = row.data if hasattr(row, 'data') else row.data
        for idx, value in zip(indices, values):
            sparse_query_vector[idx] = value
        embedding_elapsed = time.time() - embedding_start
        self.logger.info(
            "vector_search embedding done in %.2fs (query=%r, source_filter=%r)",
            embedding_elapsed,
            query,
            source_filter,
        )

        filter_expr = f"source == '{source_filter}'" if source_filter else ''
        dense_request = AnnSearchRequest(
            data=[dense_query_vector],
            anns_field='dense_vector',
            param={'metric_type': 'IP', 'params': {'nprobe': 10}},
            limit=k,
            expr=filter_expr,
        )
        sparse_request = AnnSearchRequest(
            data=[sparse_query_vector],
            anns_field='sparse_vector',
            param={'metric_type': 'IP', 'params': {}},
            limit=k,
            expr=filter_expr,
        )

        ranker = WeightedRanker(1.0, 0.7)
        milvus_start = time.time()
        results = self.client.hybrid_search(
            collection_name=self.collection_name,
            reqs=[dense_request, sparse_request],
            ranker=ranker,
            limit=k,
            output_fields=['text', 'parent_id', 'parent_content', 'source', 'timestamp'],
        )[0]
        milvus_elapsed = time.time() - milvus_start
        self.logger.info(
            "vector_search milvus done in %.2fs (hits=%d, query=%r, source_filter=%r)",
            milvus_elapsed,
            len(results),
            query,
            source_filter,
        )

        sub_chunks = [self._doc_from_hit(hit['entity']) for hit in results]
        parent_docs = self._get_unique_parent_docs(sub_chunks)
        if len(parent_docs) < 2:
            total_elapsed = time.time() - search_start
            self.logger.info(
                "vector_search finished without rerank in %.2fs (parent_docs=%d, query=%r)",
                total_elapsed,
                len(parent_docs),
                query,
            )
            return parent_docs[: conf.DOC_RERANK_TOP_K]

        if not enable_rerank:
            total_elapsed = time.time() - search_start
            self.logger.info(
                "vector_search finished with rerank disabled in %.2fs (parent_docs=%d, query=%r)",
                total_elapsed,
                len(parent_docs),
                query,
            )
            return parent_docs[: conf.DOC_RERANK_TOP_K]

        if parent_docs:
            pairs = [[query, doc.page_content] for doc in parent_docs]
            rerank_start = time.time()
            scores = self.reranker.predict(pairs)
            rerank_elapsed = time.time() - rerank_start
            self.logger.info(
                "vector_search rerank done in %.2fs (pairs=%d, query=%r)",
                rerank_elapsed,
                len(pairs),
                query,
            )
            ranked_parent_docs = []
            for score, doc in sorted(zip(scores, parent_docs), key=lambda item: item[0], reverse=True):
                doc.metadata["rerank_score"] = float(score)
                ranked_parent_docs.append(doc)
        else:
            ranked_parent_docs = []

        total_elapsed = time.time() - search_start
        self.logger.info(
            "vector_search finished in %.2fs (parent_docs=%d, query=%r)",
            total_elapsed,
            len(ranked_parent_docs),
            query,
        )
        return ranked_parent_docs[: conf.DOC_RERANK_TOP_K]

    def _get_unique_parent_docs(self, sub_chunks):
        parent_contents = set()
        unique_docs = []
        for chunk in sub_chunks:
            parent_content = chunk.metadata.get('parent_content', chunk.page_content)
            if parent_content and parent_content not in parent_contents:
                unique_docs.append(Document(page_content=parent_content, metadata=chunk.metadata))
                parent_contents.add(parent_content)
        return unique_docs

    def _doc_from_hit(self, hit):
        return Document(
            page_content=hit.get('text'),
            metadata={
                'parent_id': hit.get('parent_id'),
                'parent_content': hit.get('parent_content'),
                'source': hit.get('source'),
                'timestamp': hit.get('timestamp'),
            },
        )


if __name__ == '__main__':
    from document_processor import process_documents

    vector_store = VectorStore()
    directory_path = 'E:/AllCode/integrated_qa_system/rag_qa/data/role_kbs/学科答疑老师_data'
    print(f"embedding_function.dim-->{vector_store.embedding_function.dim}")
    documents = process_documents(directory_path)
    vector_store.add_documents(documents)
    query = 'AI学科的课程内容是什么?'
    results = vector_store.hybrid_search_with_rerank(query, source_filter='ai')
    print(f'results-->{results}')
    print(f'results-->{len(results)}')
