Week 8 Day 2 — Vector Store and Semantic Retrieval

Overview

This assignment focuses on building a semantic retrieval system using the book Crime and Punishment as the source document.

The workflow demonstrates how a document can be converted into chunks, transformed into vector embeddings using an open-source Hugging Face embedding model, stored in vector databases, and searched using semantic similarity.

The assignment also includes experiments with chunk size, chunk overlap, and vector-store implementations to understand their effect on retrieval quality.

Objectives

Load and process the Crime and Punishment document.

Split the document into manageable text chunks.

Generate vector embeddings using an open-source Hugging Face model.

Store document embeddings in a vector store.

Perform semantic similarity search.

Test retrieval using multiple natural-language queries.

Experiment with different chunk sizes and overlap values.

Compare vector-store implementations.

Analyze retrieval quality and identify a suitable configuration.

Technologies and Libraries

Python

Google Colab

LangChain

Hugging Face Sentence Transformers

Chroma

FAISS

PyPDF

RecursiveCharacterTextSplitter

Embedding Model

The assignment uses:

sentence-transformers/all-MiniLM-L6-v2

The model produces embeddings with 384 dimensions.

Workflow

Crime and Punishment PDF
          |
          v
    Text Extraction
          |
          v
    Document Chunking
          |
          v
 Hugging Face Embeddings
          |
          v
     Vector Store
       /       \
    Chroma    FAISS
       \       /
        \     /
      Semantic Search
          |
          v
   Relevant Text Chunks

Chunking Experiments

Three chunking configurations were tested while keeping the embedding model and Chroma vector store consistent.

Experiment

Chunk Size

Chunk Overlap

Baseline

1000

200

Experiment 2

500

100

Experiment 3

1500

300

Experiment 1 — 1000 / 200

The baseline configuration provided a reasonable balance between retrieved context and relevance. Some results were highly relevant while some returned surrounding passages that were not directly useful for the query.

Experiment 2 — 500 / 100

Smaller chunks generally produced more focused passages. However, some retrieved chunks contained less surrounding context, making them less complete for questions requiring broader context.

Experiment 3 — 1500 / 300

Larger chunks provided more surrounding context but sometimes included additional information that was not directly relevant to the query.

Chunking Conclusion

Based on the experiments, a medium-sized configuration such as 1000 characters with 200 characters of overlap provides a useful baseline because it balances context and retrieval precision for this dataset.

The 500/100 configuration can be useful when more focused passages are preferred, while 1500/300 can be useful when broader context is more important.

Semantic Search

The following types of questions were used to evaluate retrieval:

Why did Raskolnikov commit the murder?

What is Raskolnikov's theory about extraordinary people?

Who is Sonia and what is her relationship with Raskolnikov?

What happened to Marmeladov?

How did Sonia influence Raskolnikov?

The same queries were used across experiments so that retrieval configurations could be compared consistently.

Vector Store Comparison

Two local vector-store implementations were explored:

Chroma

Chroma was used as the primary vector store for the chunking experiments.

vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    collection_name="crime_and_punishment"
)

FAISS

FAISS was used as a second vector-store implementation.

faiss_store = FAISS.from_documents(
    documents=chunks,
    embedding=embedding_model
)

Both stores were evaluated using the same document chunks, embedding model, queries, and k=3 retrieval setting to keep the comparison controlled.

Retrieval Process

For a user query, the process is:

User Query
    |
    v
Query Embedding
    |
    v
Vector Similarity Search
    |
    v
Top-K Relevant Chunks

For example:

query = "Why did Raskolnikov commit the murder?"

results = vector_store.similarity_search(
    query,
    k=3
)

The value of k=3 means that the three most relevant chunks are returned.

Findings

The experiments demonstrate that retrieval quality depends on more than the vector store alone.

Important factors include:

Chunk size

Chunk overlap

Embedding model

Vector-store implementation

Number of retrieved chunks (k)

The wording of the query

Smaller chunks can improve focus but may lose context. Larger chunks can preserve context but may introduce irrelevant information. A medium chunk size provides a practical balance for this dataset.

The vector-store comparison also demonstrates that the same embeddings and source chunks can be indexed by different retrieval systems.

Conclusion

This assignment demonstrates the basic workflow behind vector-based semantic retrieval.

The final pipeline is:

Document
  -> Chunking
  -> Embeddings
  -> Vector Store
  -> Similarity Search
  -> Relevant Context

The experiments show why retrieval systems need to be evaluated rather than relying on a single default configuration. For this dataset, the 1000-character chunk size with 200-character overlap is a suitable baseline for further retrieval experiments.

How to Run

Open the notebook in Google Colab.

Install the required Python packages.

Load the Crime and Punishment document.

Run the preprocessing and chunking cells.

Load sentence-transformers/all-MiniLM-L6-v2.

Create the Chroma vector store.

Run the semantic-search queries.

Run the 500/100 and 1500/300 chunking experiments.

Create and test the FAISS vector store.

Compare the retrieved results and record the findings.

Project Structure

Week-8-Day-2/
│
├── assignment.ipynb
├── README.md
└── Crime_and_Punishment.pdf

Key Learning Outcomes

After completing this assignment, the learner should understand:

What vector embeddings are.

How text is converted into numerical representations.

How vector stores index embeddings.

How semantic similarity search works.

Why chunk size and overlap affect retrieval.

How to compare retrieval configurations.

How vector stores can support Retrieval-Augmented Generation (RAG) systems.