import chromadb
from sentence_transformers import SentenceTransformer,util

#Load Pretrain embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

#knowledge base
documents = [
    "Python is used for machine learning ",
    "Javas is used for enterprise application",
    "sql is used to manage databases",
    "HTML is used o create web pages",
    "Tensorflow isused for deep learning"
]
#Generate document embedding
document_embedding = model.encode(documents,convert_to_tensor=True)

# Create chromadb client
client = chromadb.PersistentClient(path="./MarvellousDB")

# Create collection 
collection = client.get_or_create_collection(
    name = "Marvellous_Knowledge",
    configuration = {"hnsw":{"space":"cosine"}}
) #hsnw = Hierarchical navigable small world

#Store documents and embeddings 
collection.upsert(
    ids=["doc1","doc2","doc3","doc4","doc5"],
    documents = documents,
    embeddings = document_embedding.tolist()
)

print("TOtal documents : ",collection.count())

#Accept question 
query = input("ENter your question")

#Generate query embedding
query_embedding = model.encode(query,convert_to_tensor=True)

# calculate similarity 
scores = util.cos_sim(query_embedding,document_embedding)[0]

#Find top 2 matching documents
top_results = scores.topk(2)

print("Top 2 relevant documnets ")

for index in top_results.indices:
    print(documents[index.item()])