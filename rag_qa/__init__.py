import os
import sys


current_dir = os.path.abspath(__file__)
rag_qa_path = os.path.dirname(current_dir)
sys.path.insert(0, rag_qa_path)
core_path = os.path.join(rag_qa_path, "core")
sys.path.insert(0, core_path)

from core.new_rag_system import RAGSystem
from core.vector_store import VectorStore
