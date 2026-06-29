import re
from typing import List, Dict, Optional

import chromadb

from ingest.embedder import Embedder


class QueryEngine:
    """Handles subject-aware retrieval across ChromaDB collections."""

    COMMAND_TERMS = [
        "describe", "explain", "evaluate", "compare", "analyse", "analyze",
        "discuss", "outline", "state", "suggest", "determine", "distinguish",
        "identify", "define", "calculate", "deduce", "predict", "sketch",
        "annotate", "estimate",
    ]

    def __init__(self, persist_dir: str = "./data/chroma_db", top_k: int = 5):
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.embedder = Embedder()
        self.top_k = top_k

    def detect_command_term(self, question: str) -> Optional[str]:
        """Detect the IB command term from the question."""
        question_lower = question.lower()
        for term in sorted(self.COMMAND_TERMS, key=len, reverse=True):
            pattern = r"\b" + re.escape(term) + r"\b"
            if re.search(pattern, question_lower):
                return term
        return None

    def detect_subject(self, question: str) -> Optional[str]:
        """Detect which subject the question targets. None = all subjects."""
        question_lower = question.lower()

        physics_terms = [
            "force", "energy", "motion", "wave", "electric", "magnetic",
            "field", "particle", "nuclear", "thermal", "quantum", "circuit",
            "resistance", "voltage", "current", "momentum", "acceleration",
            "gravit", "photon", "electron", "proton", "neutron", "wavelength",
            "frequency", "amplitude", "refraction", "diffraction",
        ]
        chem_terms = [
            "bond", "molecule", "atom", "reaction", "oxidation", "reduction",
            "acid", "base", "pH", "equilibrium", "enthalpy", "entropy",
            "organic", "polymer", "electrolysis", "titration", "catalyst",
            "periodic", "ion", "isomer", "alkane", "alkene", "alcohol",
        ]
        bio_terms = [
            "cell", "DNA", "RNA", "protein", "enzyme", "photosynthesis",
            "respiration", "mitosis", "meiosis", "gene", "evolution",
            "ecosystem", "membrane", "organelle", "chromosome", "allele",
            "genotype", "phenotype", "species", "population", "homeostasis",
            "neuron", "hormone", "receptor", "antibody",
        ]

        physics_score = sum(1 for t in physics_terms if t in question_lower)
        chem_score = sum(1 for t in chem_terms if t in question_lower)
        bio_score = sum(1 for t in bio_terms if t in question_lower)

        scores = {"physics": physics_score, "chemistry": chem_score, "biology": bio_score}

        if not any(scores.values()):
            return None

        best = max(scores, key=scores.get)
        second_best = sorted(scores.values(), reverse=True)[1]

        if scores[best] > second_best * 1.5 and scores[best] >= 2:
            return best

        explicit_match = re.search(
            r"\b(physics|chemistry|biology)\b", question_lower
        )
        if explicit_match:
            return explicit_match.group(1)

        return None

    def detect_level(self, question: str) -> Optional[str]:
        """Detect SL vs HL from the question."""
        question_lower = question.lower()
        if re.search(r"\bHL\b", question_lower):
            return "HL"
        if re.search(r"\bSL\b", question_lower):
            return "SL"
        return None

    def search(self, query: str, subject: Optional[str] = None, top_k: Optional[int] = None) -> List[Dict]:
        """Search across collections for the query. Returns ranked documents."""
        k = top_k or self.top_k
        query_embedding = self.embedder.embed_query(query)

        doc_types = ["mark_schemes", "syllabus", "examiner_reports"]
        subjects = [subject] if subject else ["physics", "chemistry", "biology"]

        all_results = []

        for subj in subjects:
            for doc_type in doc_types:
                collection_name = f"ib_rag_{subj}_{doc_type}"
                try:
                    collection = self.client.get_collection(name=collection_name)
                    results = collection.query(
                        query_embeddings=[query_embedding],
                        n_results=k,
                        include=["documents", "metadatas", "distances"],
                    )

                    if results["ids"] and results["ids"][0]:
                        for i, doc_id in enumerate(results["ids"][0]):
                            all_results.append({
                                "content": results["documents"][0][i],
                                "metadata": results["metadatas"][0][i],
                                "distance": results["distances"][0][i],
                                "collection": collection_name,
                            })
                except Exception:
                    continue

        all_results.sort(key=lambda x: x["distance"])

        seen = set()
        deduped = []
        for r in all_results:
            key = r["content"][:100]
            if key not in seen:
                seen.add(key)
                deduped.append(r)

        return deduped[:k]

    def analyze_question(self, question: str) -> Dict:
        """Full question analysis: command term, subject, level."""
        return {
            "question": question,
            "command_term": self.detect_command_term(question),
            "detected_subject": self.detect_subject(question),
            "detected_level": self.detect_level(question),
            "results": self.search(question),
        }
