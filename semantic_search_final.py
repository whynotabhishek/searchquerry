# semantic search + rag pipeline
# mini project

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from sentence_transformers import SentenceTransformer
import faiss
from sklearn.decomposition import PCA
from langchain_core.embeddings import Embeddings
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS as LangchainFAISS
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_classic.chains import RetrievalQA
from langchain_groq import ChatGroq


# ---- SECTION 1: DATA CLEANING ----

print("loading data...")
df = pd.read_csv("Dataset-SA.csv")
print(f"loaded {len(df)} rows")

# rename columns
df = df.rename(columns={"Rate": "Score", "Review": "Text"})
df["Id"] = range(1, len(df) + 1)
df = df[["Id", "Score", "Summary", "Text"]].copy()

# clean up scores
df["Score"] = pd.to_numeric(df["Score"], errors="coerce")
df = df.dropna()
df = df[df["Score"].isin([1, 2, 3, 4, 5])].copy()
df["Score"] = df["Score"].astype(int)

# remove duplicates
df = df.drop_duplicates(subset="Text").reset_index(drop=True)
print(f"after cleaning: {len(df)} rows")

# sample 10k rows (or use all if less)
n = min(10000, len(df))
if n < len(df):
    df = df.sample(n=n, random_state=42).reset_index(drop=True)
# df = df.head(500)  # used for testing
print(f"using {len(df)} rows")

# combine summary and text
df["combined_text"] = df["Summary"].astype(str) + ". " + df["Text"].astype(str)
print("done cleaning!")


# ---- SECTION 2: EMBEDDINGS ----

print("\nloading model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

print(f"encoding {len(df)} reviews...")
embeddings = model.encode(df["combined_text"].tolist(), batch_size=256, show_progress_bar=True)
embeddings = np.array(embeddings)
print(f"embeddings shape: {embeddings.shape}")

# save
np.save("embeddings.npy", embeddings)
df.to_csv("reviews_clean.csv", index=False)
print("saved embeddings.npy and reviews_clean.csv")


# ---- SECTION 3: PCA VISUALIZATION ----

print("\ndoing PCA...")
pca = PCA(n_components=2)
pca_result = pca.fit_transform(embeddings)

fig, ax = plt.subplots(figsize=(10, 7))
scatter = ax.scatter(pca_result[:, 0], pca_result[:, 1],
                     c=df["Score"].values, cmap="RdYlGn", alpha=0.6, s=15)
plt.colorbar(scatter, label="Star Rating")
ax.set_xlabel("PCA 1")
ax.set_ylabel("PCA 2")
ax.set_title("Review Embeddings (PCA)")
plt.tight_layout()
plt.savefig("pca_plot.png", dpi=150)
plt.close()
print("saved pca_plot.png")


# ---- SECTION 4: FAISS INDEXING + SEMANTIC SEARCH ----

print("\nbuilding faiss index...")

# load and normalize
embeddings = np.load("embeddings.npy").astype("float32")
faiss.normalize_L2(embeddings)

# build index
index = faiss.IndexFlatIP(384)
index.add(embeddings)
print(f"index has {index.ntotal} vectors")

# save index
faiss.write_index(index, "reviews.faiss")
print("saved reviews.faiss")

# reload clean data
df = pd.read_csv("reviews_clean.csv")

# search function
def semantic_search(query, top_k=3):
    q = model.encode([query])
    q = np.array(q).astype("float32")
    faiss.normalize_L2(q)
    dists, idxs = index.search(q, top_k)

    results = []
    for rank, (i, s) in enumerate(zip(idxs[0], dists[0]), 1):
        results.append({
            "rank": rank,
            "score": round(float(s), 4),
            "stars": int(df["Score"].iloc[i]),
            "summary": df["Summary"].iloc[i],
            "text": str(df["Text"].iloc[i])[:200]
        })
    return pd.DataFrame(results)

# test with 2 queries
queries = ["delicious chocolate", "terrible taste"]
all_results = {}

for q in queries:
    print(f"\nquery: '{q}'")
    res = semantic_search(q, top_k=3)
    all_results[q] = res
    print(res.to_string(index=False))

# plot results
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for i, q in enumerate(queries):
    res = all_results[q]
    labels = ["#" + str(r) for r in res["rank"]]
    axes[i].barh(labels[::-1], res["score"][::-1], color="#3498db")
    axes[i].set_xlabel("Similarity")
    axes[i].set_title(f'"{q}"')
    axes[i].set_xlim(0, 1)

plt.suptitle("Search Results", fontsize=13)
plt.tight_layout()
plt.savefig("search_results.png", dpi=150)
plt.close()
print("\nsaved search_results.png")


# ---- SECTION 5: RAG PIPELINE ----

print("\nsetting up RAG...")

# langchain embeddings wrapper
class SBERTEmbeddings(Embeddings):
    def __init__(self):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

    def embed_documents(self, texts):
        vecs = self.model.encode(texts)
        vecs = np.array(vecs).astype("float32")
        faiss.normalize_L2(vecs)
        return vecs.tolist()

    def embed_query(self, text):
        vec = self.model.encode([text])
        vec = np.array(vec).astype("float32")
        faiss.normalize_L2(vec)
        return vec[0].tolist()

# create documents
documents = []
for i, row in df.iterrows():
    doc = Document(
        page_content=str(row["combined_text"]),
        metadata={"summary": str(row["Summary"]), "score": int(row["Score"]), "review_id": int(row["Id"])}
    )
    documents.append(doc)
print(f"created {len(documents)} documents")

# build vector store with existing index
sbert = SBERTEmbeddings()
docstore = InMemoryDocstore({str(i): documents[i] for i in range(len(documents))})
id_map = {i: str(i) for i in range(len(documents))}

vector_store = LangchainFAISS(
    embedding_function=sbert, index=index,
    docstore=docstore, index_to_docstore_id=id_map
)

retriever = vector_store.as_retriever(search_kwargs={"k": 3})

# setup llm
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=os.environ.get("GROQ_API_KEY"),
    temperature=0.3,
    max_tokens=1024
)

# build chain
qa_chain = RetrievalQA.from_chain_type(
    llm=llm, chain_type="stuff",
    retriever=retriever, return_source_documents=True
)
print("rag chain ready!")

# ask 1 question
question = "What do people say about chocolate products?"
print(f"\nQ: {question}")
try:
    result = qa_chain.invoke({"query": question})
    print(f"A: {result['result']}")
    print("\nsource docs:")
    for j, doc in enumerate(result["source_documents"], 1):
        print(f"  [{j}] score={doc.metadata['score']} | {doc.metadata['summary']}")
except Exception as e:
    print(f"error: {e}")


# ---- SECTION 6: EVALUATION ----

print("\n\nevaluating retrieval...")

def evaluate_retrieval(query, relevant_scores, k=3):
    docs = retriever.invoke(query)
    stars = [doc.metadata["score"] for doc in docs]
    relevant = sum(1 for s in stars if s in relevant_scores)
    total_relevant = len(df[df["Score"].isin(relevant_scores)])

    precision = relevant / k
    recall = relevant / min(total_relevant, 1000)

    return {
        "query": query,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "stars": stars
    }

# test 2 pairs
eval_pairs = [
    ("delicious food", {4, 5}),
    ("terrible product", {1, 2})
]

eval_results = []
for q, scores in eval_pairs:
    r = evaluate_retrieval(q, scores, k=3)
    eval_results.append(r)

# print table
print(f"\n{'Query':<25} {'Precision@3':<15} {'Recall@3':<15} {'Stars'}")
print("-" * 70)
for r in eval_results:
    print(f"{r['query']:<25} {r['precision']:<15} {r['recall']:<15} {r['stars']}")

# plot
fig, ax = plt.subplots(figsize=(8, 5))
labels = [r["query"] for r in eval_results]
prec = [r["precision"] for r in eval_results]
rec = [r["recall"] for r in eval_results]

x = np.arange(len(labels))
w = 0.35
ax.bar(x - w/2, prec, w, label="Precision@K", color="#3498db")
ax.bar(x + w/2, rec, w, label="Recall@K", color="#e74c3c")
ax.set_xlabel("Query")
ax.set_ylabel("Score")
ax.set_title("Precision@K and Recall@K")
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.legend()
ax.set_ylim(0, 1.1)
plt.tight_layout()
plt.savefig("evaluation_results.png", dpi=150)
plt.close()
print("saved evaluation_results.png")


# ---- DONE ----

print("\n" + "="*50)
print("ALL DONE!")
print("="*50)

for f in ["embeddings.npy", "reviews_clean.csv", "reviews.faiss",
          "pca_plot.png", "search_results.png", "evaluation_results.png"]:
    if os.path.exists(f):
        size = os.path.getsize(f)
        print("  [ok] {} - {:.1f} KB".format(f, size / 1024))
    else:
        print(f"  [MISSING] {f}")

print("\nproject complete!")
