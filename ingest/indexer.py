import os
from typing import List, Dict, Optional

import chromadb
from chromadb.config import Settings as ChromaSettings

from config import CONFIG
from ingest.embedder import Embedder
from ingest.loader import MarkSchemeLoader


class Indexer:
    """Manages ChromaDB ingestion and collection management."""

    def __init__(self, persist_dir: str = CONFIG["chroma"]["persist_dir"], embedder: Optional[Embedder] = None):
        self.persist_dir = persist_dir
        os.makedirs(persist_dir, exist_ok=True)

        self.client = chromadb.PersistentClient(
            path=persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self.embedder = embedder or Embedder()

    def get_collection_name(self, subject: str, doc_type: str) -> str:
        """Generate a consistent collection name."""
        return f"ib_rag_{subject}_{doc_type}"

    def collection_exists(self, subject: str, doc_type: str) -> bool:
        """Check if a collection already exists."""
        name = self.get_collection_name(subject, doc_type)
        existing = self.client.list_collections()
        return name in [c.name for c in existing]

    def index_subject(self, subject: str, data_dir: str) -> int:
        """Index all documents for a subject. Returns number of chunks ingested."""
        loader = MarkSchemeLoader()
        total = 0

        doc_types = {
            "mark_schemes": "mark_schemes",
            "syllabus": "syllabus",
            "examiner_reports": "examiner_reports",
        }

        for dir_name, doc_type in doc_types.items():
            source_dir = os.path.join(data_dir, dir_name)
            if not os.path.isdir(source_dir):
                print(f"  Skipping {doc_type}: directory not found ({source_dir})")
                continue

            docs = loader.load_directory(source_dir, subject, doc_type)
            if not docs:
                print(f"  No documents found for {subject}/{doc_type}")
                continue

            collection_name = self.get_collection_name(subject, doc_type)

            try:
                self.client.delete_collection(name=collection_name)
            except Exception:
                pass

            collection = self.client.create_collection(
                name=collection_name, metadata={"hnsw:space": "cosine"}
            )
            texts = [d["content"] for d in docs]
            metadatas = [d["metadata"] for d in docs]
            ids = [f"{subject}_{doc_type}_{i}" for i in range(len(docs))]

            embeddings = self.embedder.embed_documents(texts)

            batch_size = 100
            for i in range(0, len(texts), batch_size):
                end = min(i + batch_size, len(texts))
                collection.add(
                    embeddings=embeddings[i:end],
                    documents=texts[i:end],
                    metadatas=metadatas[i:end],
                    ids=ids[i:end],
                )

            total += len(docs)
            print(f"  Indexed {len(docs)} chunks for {subject}/{doc_type}")

        return total

    def index_all_subjects(self, subjects: List[str], base_data_dir: str = "./data") -> Dict[str, int]:
        """Index all subjects. Returns {subject: chunk_count}."""
        results = {}
        for subject in subjects:
            data_dir = os.path.join(base_data_dir, subject.lower())
            print(f"\nIndexing {subject} from {data_dir}...")
            count = self.index_subject(subject.lower(), data_dir)
            results[subject] = count
        return results

    def get_collection_stats(self) -> Dict:
        """Get summary stats for all collections."""
        stats = {}
        for collection in self.client.list_collections():
            stats[collection.name] = {
                "count": collection.count(),
                "metadata": collection.metadata,
            }
        return stats
