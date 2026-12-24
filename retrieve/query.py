import re
from typing import List, Dict, Optional

import chromadb
from chromadb.config import Settings as ChromaSettings
from chromadb.errors import NotFoundError

from config import CONFIG
from ingest.embedder import Embedder


class QueryEngine:
    """Handles subject-aware retrieval across ChromaDB collections."""

    COMMAND_TERMS = [
        "describe", "explain", "evaluate", "compare", "analyse", "analyze",
        "discuss", "outline", "state", "suggest", "determine", "distinguish",
        "identify", "define", "calculate", "deduce", "predict", "sketch",
        "annotate", "estimate",
    ]

    def __init__(
        self,
        persist_dir: str = CONFIG["chroma"]["persist_dir"],
        top_k: int = CONFIG["retrieval"]["top_k"],
        threshold: float = CONFIG["retrieval"]["similarity_threshold"],
        embedder: Optional[Embedder] = None,
    ):
        self.client = chromadb.PersistentClient(
            path=persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self.embedder = embedder or Embedder()
        self.top_k = top_k
        self.threshold = threshold

    def detect_command_term(self, question: str) -> Optional[str]:
        """Detect the IB command term: the first one that opens a clause, else the first anywhere."""
        term = r"(" + "|".join(self.COMMAND_TERMS) + r")\b"
        # Clause openers first, so "In the ground state, explain..." is "explain", not "state"
        match = re.search(r"(?:^|[.?!,;:]\s+)" + term, question.lower()) or re.search(r"\b" + term, question.lower())
        if not match:
            return None
        return "analyse" if match.group(1) == "analyze" else match.group(1)

    def detect_subject(self, question: str) -> Optional[str]:
        """Detect which subject the question targets. None = all subjects."""
        question_lower = question.lower()

        physics_terms = [
            "force", "energy", "motion", "wave", "electric", "magnetic",
            "field", "particle", "nuclear", "thermal", "quantum", "circuit",
            "resistance", "voltage", "current", "momentum", "acceleration",
            "gravity", "gravitational", "photon", "electron", "proton", "neutron", "wavelength",
            "frequency", "amplitude", "refraction", "diffraction",
        ]
        chem_terms = [
            "bond", "bonding", "molecule", "atom", "reaction", "oxidation", "reduction",
            "acid", "base", "ph", "equilibrium", "enthalpy", "entropy",
            "organic", "polymer", "electrolysis", "titration", "catalyst",
            "periodic", "ion", "ionic", "isomer", "alkane", "alkene", "alcohol",
        ]
        bio_terms = [
            "cell", "dna", "rna", "protein", "enzyme", "photosynthesis",
            "respiration", "mitosis", "meiosis", "gene", "evolution",
            "ecosystem", "membrane", "organelle", "chromosome", "allele",
            "genotype", "phenotype", "species", "population", "homeostasis",
            "neuron", "hormone", "receptor", "antibody",
        ]

        def score(terms):
            return sum(1 for t in terms if re.search(rf"\b{t}s?\b", question_lower))

        physics_score = score(physics_terms)
        chem_score = score(chem_terms)
        bio_score = score(bio_terms)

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
        match = re.search(r"\b(HL|SL)\b", question, re.IGNORECASE)
        return match.group(1).upper() if match else None

    def search(
        self,
        query: str,
        subject: Optional[str] = None,
        level: Optional[str] = None,
        top_k: Optional[int] = None,
    ) -> List[Dict]:
        """Search across collections. Returns ranked documents above the similarity threshold."""
        k = top_k or self.top_k
        query_embedding = self.embedder.embed_query(query)

        doc_types = ["mark_schemes", "syllabus", "examiner_reports"]
        subjects = [subject] if subject else CONFIG["subjects"]
        # HL students are examined on SL material too, so only SL needs a filter
        where = {"level": {"$ne": "HL"}} if level == "SL" else None

        all_results = []

        for subj in subjects:
            for doc_type in doc_types:
                collection_name = f"ib_rag_{subj}_{doc_type}"
                try:
                    collection = self.client.get_collection(name=collection_name)
                    results = collection.query(
                        query_embeddings=[query_embedding],
                        n_results=k,
                        where=where,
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
                except NotFoundError:  # nothing indexed for this subject and type
                    continue

        all_results = [r for r in all_results if 1 - r["distance"] >= self.threshold]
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
        }
