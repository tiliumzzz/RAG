from sentence_transformers import SentenceTransformer
from pymilvus import connections, Collection

connections.connect(host="127.0.0.1", port="19530")
collection = Collection("rag_docs")
collection.load()

model = SentenceTransformer("all-MiniLM-L6-v2")

query = input("Введите запрос: ")
query_vec = model.encode([query]).tolist()

results = collection.search(
    data=query_vec,
    anns_field="vector",
    param={"metric_type": "COSINE", "params": {"ef": 64}},
    limit=3,
    output_fields=["text", "source"],
)

for i, hits in enumerate(results):
    print(f"\n=== Top-3 для: {query} ===")
    for j, hit in enumerate(hits):
        print(f"\n[{j+1}] score={hit.score:.4f} | source={hit.entity.get('source')}")
        print(hit.entity.get('text')[:300] + "...")