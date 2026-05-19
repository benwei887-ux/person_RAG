# E:\AllCode\integrated_qa_system\rag_qa\create_vector_store.py
import sys
import os

# 获取当前文件所在目录的绝对路径
current_dir = os.path.dirname(os.path.abspath(__file__))
rag_qa_path = os.path.dirname(current_dir)
sys.path.insert(0, rag_qa_path)
project_root = os.path.dirname(rag_qa_path)
sys.path.insert(0, project_root)

from core.document_processor import process_documents
from core.vector_store import VectorStore
from base import logger

def main():
    # 初始化向量存储
    logger.info("正在初始化向量存储...")
    vector_store = VectorStore()

    # 指定要处理的学科数据目录
    data_dirs = [
        r'E:\AllCode\integrated_qa_system\rag_qa\data\ai_data',
        # 可以添加更多学科目录
        # r'E:\AllCode\integrated_qa_system\rag_qa\data\java_data',
    ]

    for directory_path in data_dirs:
        if os.path.exists(directory_path):
            logger.info(f"开始处理：{directory_path}")

            # 处理文档并切分
            child_chunks = process_documents(directory_path)
            logger.info(f"处理完成，共 {len(child_chunks)} 个子块")

            # 添加到向量数据库
            vector_store.add_documents(child_chunks)

            logger.info(f"{directory_path} 处理完成")
        else:
            logger.warning(f"目录不存在：{directory_path}")

    logger.info("所有数据处理完成")

    # 测试检索
    query = "AI 学科的课程内容是什么"
    results = vector_store.hybrid_search_with_rerank(query, source_filter='ai')
    logger.info(f"测试检索结果：{len(results)} 个文档")
    for i, doc in enumerate(results):
        logger.info(f"结果 {i+1}: {doc.page_content[:50]}...")

if __name__ == '__main__':
    main()
