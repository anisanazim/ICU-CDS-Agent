from src.vector_db.indexer import hybrid_search
from src.vector_db.client import get_client
from dotenv import load_dotenv
import os

load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
client = get_client()
results = hybrid_search(
    query="PEEP settings ARDS mechanical ventilation tidal volume",
    collection_names=["ClinicalGuideline"],
    top_k=5,
    alpha=0.25,
    client=client,
)
client.close()

for r in results:
    score = r['score']
    passed = score >= 0.15   # new guideline threshold
    print(f"{'PASS' if passed else 'FAIL'} | {score:.3f} | {r['source']} | {r['content'][:100]}")