# GenAI Semantic Search using ChromaDB

## Overview

This project demonstrates a basic implementation of **Semantic Search** using Python, Sentence Transformers, and ChromaDB.

Unlike traditional keyword-based search, semantic search focuses on understanding the contextual meaning of text. It converts documents and user queries into numerical vector embeddings and identifies relevant documents based on semantic similarity.

The project uses a pretrained Sentence Transformer model to generate embeddings and Cosine Similarity to retrieve the top matching documents.

## Technologies Used

- **Python** – Core programming language.
- **Sentence Transformers** – Generates semantic text embeddings.
- **all-MiniLM-L6-v2** – Pretrained sentence embedding model.
- **ChromaDB** – Vector database for storing and managing document embeddings.
- **PyTorch** – Tensor-based embedding operations.
- **Cosine Similarity** – Measures semantic similarity between vectors.

## Project Workflow

1. Load the pretrained `all-MiniLM-L6-v2` embedding model.
2. Define a small knowledge base containing text documents.
3. Convert documents into numerical vector embeddings.
4. Initialize a persistent ChromaDB client.
5. Create a collection using cosine distance.
6. Store document IDs, text, and embeddings in ChromaDB.
7. Accept a natural-language query from the user.
8. Generate an embedding for the query.
9. Calculate cosine similarity against document embeddings.
10. Retrieve and display the top 2 most relevant documents.

## Key Concepts Implemented

### 1. Text Embeddings
Convert textual information into numerical vector representations that capture semantic meaning.

### 2. Vector Database
Use ChromaDB to persistently store document embeddings for vector-based retrieval.

### 3. Cosine Similarity
Measure the similarity between query and document embeddings to identify semantically related content.

### 4. Semantic Search
Retrieve relevant information based on contextual meaning rather than exact keyword matching.

## Installation

Clone the repository:

```bash
git clone https://github.com/your-username/genai-semantic-search-chromadb.git
```

Navigate to the project directory:

```bash
cd genai-semantic-search-chromadb
```

Install the dependencies:

```bash
pip install chromadb sentence-transformers torch
```

## Execution

Run the Python script:

```bash
python 17_genAI_semantic_search_chromadb.py
```

Enter a natural-language question when prompted.

The program calculates semantic similarity and displays the top 2 matching documents.

## Example Knowledge Base

- Python is used for machine learning.
- Java is used for enterprise applications.
- SQL is used to manage databases.
- HTML is used to create web pages.
- TensorFlow is used for deep learning.

## Learning Outcomes

- Understanding semantic search and vector embeddings.
- Working with pretrained Sentence Transformer models.
- Implementing cosine similarity for information retrieval.
- Exploring persistent vector storage using ChromaDB.
- Understanding fundamental concepts used in GenAI and Retrieval-Augmented Generation (RAG).

## Future Enhancements

- Integrate a larger external knowledge base.
- Implement ChromaDB's native similarity query functionality.
- Retrieve configurable top-K results.
- Build a document-based semantic search application.
- Extend the implementation into a Retrieval-Augmented Generation (RAG) pipeline.

## Author

**Aarti Wamane**

M.Tech Computer Engineering | Python | Machine Learning | Deep Learning | Generative AI

GitHub: [aartiwamane](https://github.com/aartiwamane)
