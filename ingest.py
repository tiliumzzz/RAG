import os
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from pymilvus import connections, Collection, CollectionSchema, FieldSchema, DataType, utility

# 1. Подключение к Milvus
connections.connect(host="127.0.0.1", port="19530")
print("Connected to Milvus")

# 2. Модель эмбеддингов (лёгкая, 384-мерная)
model = SentenceTransformer("all-MiniLM-L6-v2")
DIM = 384

# 3. Создание коллекции (если её нет)
COLLECTION_NAME = "rag_docs"

if utility.has_collection(COLLECTION_NAME):
    utility.drop_collection(COLLECTION_NAME)

fields = [
    FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
    FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=2000),
    FieldSchema(name="source", dtype=DataType.VARCHAR, max_length=500),
    FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=DIM),
]
schema = CollectionSchema(fields)
collection = Collection(name=COLLECTION_NAME, schema=schema)

# Индекс HNSW
index_params = {
    "index_type": "HNSW",
    "metric_type": "COSINE",
    "params": {"M": 16, "efConstruction": 64},
}
collection.create_index(field_name="vector", index_params=index_params)
collection.load()
print("Collection created and loaded")

# 4. Чтение PDF и чанкинг
def chunk_text(text, chunk_size=500, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
    return [c.strip() for c in chunks if len(c.strip()) > 20]

all_chunks = []
all_sources = []

for filename in os.listdir("docs"):
    if not filename.lower().endswith(".pdf"):
        continue
    path = os.path.join("docs", filename)

    # Пропускаем пустые файлы
    if os.path.getsize(path) == 0:
        print(f"Skipping empty file: {filename}")
        continue

    reader = PdfReader(path)
    full_text = ""
    for page in reader.pages:
        full_text += page.extract_text() or ""
    chunks = chunk_text(full_text)
    for ch in chunks:
        all_chunks.append(ch)
        all_sources.append(filename)
    print(f"{filename}: {len(chunks)} chunks")

print(f"Total chunks: {len(all_chunks)}")

# 5. Эмбеддинги и вставка
if not all_chunks:
    print("No chunks found. Put PDF files into docs/ folder.")
    exit()

embeddings = model.encode(all_chunks, show_progress_bar=True).tolist()

entities = [all_chunks, all_sources, embeddings]
collection.insert(entities)
collection.flush()
print(f"Inserted {collection.num_entities} entities")