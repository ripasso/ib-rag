import re
from pathlib import Path
from typing import List, Dict

from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CONFIG


class MarkSchemeLoader:
    """Loads and chunks IB mark schemes, syllabi, and examiner reports."""

    def __init__(
        self,
        chunk_size: int = CONFIG["embedding"]["chunk_size"],
        chunk_overlap: int = CONFIG["embedding"]["chunk_overlap"],
    ):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n## ", "\n# ", "\n\n", "\n", ". ", " "],
        )

    def load_file(self, filepath: str, subject: str, doc_type: str) -> List[Dict]:
        """Load a single file, chunk it, and return documents with metadata."""
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {filepath}")

        text = path.read_text(encoding="utf-8")

        metadata = self._extract_metadata(text, subject, doc_type, path.stem)
        chunks = self.splitter.split_text(text)

        documents = []
        for i, chunk in enumerate(chunks):
            doc = {
                "content": chunk,
                "metadata": {
                    **metadata,
                    "chunk_index": i,
                    "source_file": str(path),
                },
            }
            documents.append(doc)

        return documents

    def load_directory(self, dirpath: str, subject: str, doc_type: str) -> List[Dict]:
        """Load all .txt and .md files in a directory."""
        path = Path(dirpath)
        if not path.exists():
            raise FileNotFoundError(f"Directory not found: {dirpath}")

        all_docs = []
        for filepath in sorted(path.glob("*")):
            if filepath.suffix.lower() in (".txt", ".md"):
                try:
                    docs = self.load_file(str(filepath), subject, doc_type)
                    all_docs.extend(docs)
                except Exception as e:
                    print(f"Warning: failed to load {filepath}: {e}")

        return all_docs

    def _extract_metadata(self, text: str, subject: str, doc_type: str, filename: str) -> Dict:
        """Extract metadata like year, paper, level from the document."""
        meta = {
            "subject": subject,
            "doc_type": doc_type,
            "level": "both",
        }

        # \b treats "_" as part of a word, so check for neighbouring letters instead
        levels = set(re.findall(r"(?<![a-z])(sl|hl)(?![a-z])", filename.lower()))
        if len(levels) == 1:
            meta["level"] = levels.pop().upper()

        year_match = re.search(r"(20\d{2})", filename)
        if year_match:
            meta["year"] = int(year_match.group(1))

        tz_match = re.search(r"(TZ[12]|tz[12])", filename)
        if tz_match:
            meta["timezone"] = tz_match.group(1).upper()

        paper_match = re.search(r"(?<![a-z])(?:paper|p)[ _-]?(\d)", filename.lower())
        if paper_match:
            meta["paper"] = int(paper_match.group(1))

        heading = re.search(r"^# (.+)$", text, re.MULTILINE)
        meta["title"] = heading.group(1).strip() if heading else filename

        return meta
