"""Index everything under data/<subject>/: python -m ingest"""
from ingest.indexer import Indexer

if __name__ == "__main__":
    print(Indexer().index_all_subjects(["physics", "chemistry", "biology"]))
