Week 8 Day 3 — RAG Application with Gemini and Persistent Chat History
Overview
This assignment builds upon the vector store created in Week 8 Day 2 to develop a complete Retrieval-Augmented Generation (RAG) application. The system answers questions about the book Crime and Punishment using a Gemini LLM, retrieves relevant context from a vector store, and maintains conversation history across multiple turns.

The application is implemented in three progressive steps:

Step 1: Single-turn chat with no history

Step 2: Multi-turn chat with in-memory history

Step 3: Multi-turn chat with persistent database storage

Objectives
Integrate a vector store with a large language model for RAG.

Implement a chat interface with single-turn and multi-turn capabilities.

Maintain conversation history using in-memory storage.

Persist chat history using a relational database (Supabase).

Test the RAG system with natural-language questions about the book.

Evaluate retrieval and generation quality.

Technologies and Libraries
Python

Google Colab

Google Generative AI (Gemini 3.6-flash)

LangChain

Hugging Face Sentence Transformers

Chroma (vector store from Day 2)

Supabase (relational database)

Requests (REST API calls)

UUID (session management)

Embedding Model
The assignment uses the same embedding model as Day 2:

sentence-transformers/all-MiniLM-L6-v2

The model produces embeddings with 384 dimensions.

LLM Model
The Gemini model used for generation is:

models/gemini-3.6-flash

This model is accessed via the Google Generative AI API.

Workflow
text
Crime and Punishment Vector Store (from Day 2)
          |
          v
    User Question
          |
          v
    Vector Retrieval
          |
          v
    Context + Question
          |
          v
    Gemini LLM
          |
          v
    Generated Answer
          |
          v
    Save to History
RAG Implementation
Vector Store Loading
The vector store created in Day 2 is loaded from disk:

python
vector_store = Chroma(
    collection_name="crime_and_punishment",
    embedding_function=embedding_model,
    persist_directory="/content/crime_vector_store"
)
RAG Function
The core RAG function retrieves relevant chunks and generates answers:

python
def get_rag_response(question, history=None):
    results = vector_store.similarity_search(question, k=5)
    context = "\n\n".join([doc.page_content for doc in results])
    
    if history:
        history_text = "\n".join([f"{msg['role']}: {msg['content']}" for msg in history])
        prompt = f"""
Context from Crime and Punishment:
{context}

Previous conversation:
{history_text}

Question: {question}

Answer based on context above.
"""
    else:
        prompt = f"""
Context from Crime and Punishment:
{context}

Question: {question}

Answer based on context above.
"""
    
    response = model.generate_content(prompt)
    return response.text
Step 1: Single-Turn Chat
In this step, each question is answered independently without maintaining any history.

Implementation
python
def step1_chat():
    while True:
        question = input("You: ")
        if question.lower() in ['quit', 'exit']:
            break
        response = get_rag_response(question, history=None)
        print(f"Bot: {response}")
Features
No conversation memory

Each query is independent

Simple Q&A interface

Step 2: Multi-Turn Chat with In-Memory History
In this step, the conversation history is stored in memory within the session.

Implementation
python
history = []

while True:
    question = input("You: ")
    if question.lower() in ['quit', 'exit']:
        break
    
    response = get_rag_response(question, history=history)
    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": response})
    
    print(f"Bot: {response}")
Features
Remembers previous questions and answers

History stored in RAM only

Resets when the session ends

Step 3: Multi-Turn Chat with Database Persistence
In this step, conversation history is stored in a Supabase relational database, allowing persistence across sessions.

Database Schema
sql
CREATE TABLE chats (
    id BIGSERIAL PRIMARY KEY,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    message TEXT NOT NULL,
    timestamp TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);
Implementation
python
def save_message(session_id, role, message):
    headers = {
        'apikey': SUPABASE_KEY,
        'Authorization': f'Bearer {SUPABASE_KEY}',
        'Content-Type': 'application/json'
    }
    data = {
        "session_id": session_id,
        "role": role,
        "message": message
    }
    response = requests.post(
        f'{SUPABASE_URL}/rest/v1/chats',
        headers=headers,
        json=data
    )
    return response.status_code == 201

def load_history(session_id):
    headers = {
        'apikey': SUPABASE_KEY,
        'Authorization': f'Bearer {SUPABASE_KEY}'
    }
    url = f'{SUPABASE_URL}/rest/v1/chats?session_id=eq.{session_id}&order=timestamp.asc'
    response = requests.get(url, headers=headers)
    if response.status_code == 200:
        return response.json()
    return []
Features
Persistent storage across sessions

Session-based conversation tracking

Messages saved to cloud database

Can continue conversations after restart

Testing and Results
Sample Questions
The following questions were used to test the RAG system:

Who is Sonia?

What is Raskolnikov's theory?

What happens to Marmeladov?

What is the crime Raskolnikov committed?

Response Quality
Question	Bot Response Quality
Who is Sonia?	Accurate description from context
What is Raskolnikov's theory?	Honest: theory not fully explained in context
What happens to Marmeladov?	Accurate events retrieved
What is the crime?	Accurate details from context
Key Observations
The RAG system provides honest answers based on retrieved context.

When context is insufficient, the bot acknowledges this rather than hallucinating.

History enables coherent multi-turn conversations.

Database persistence allows conversation continuation across sessions.

Retrieval and Generation Process
For each user query:

text
User Question
     |
     v
Vector Similarity Search (k=5)
     |
     v
Retrieved Context Chunks
     |
     v
Prompt Construction
(History + Context + Question)
     |
     v
Gemini LLM
     |
     v
Generated Answer
     |
     v
Save to Database
Database Configuration
Supabase Setup
Create a Supabase project

Run the SQL schema to create the chats table

Enable Row Level Security (RLS)

Create access policies

API Credentials
The following secrets are stored in Colab:

GEMINI_API_KEY: Google Gemini API key

SUPABASE_URL: Supabase project URL

SUPABASE_KEY: Supabase service_role key

Project Structure
text
Week-8-Day-3/
│
├── assignment.ipynb
├── README.md
├── crime_vector_store/          (from Day 2)
└── crime_chat.db                (SQLite fallback)
How to Run
Open the notebook in Google Colab.

Add API secrets (Gemini and Supabase) to Colab secrets.

Run the installation cell.

Run the imports cell.

Configure Gemini with the correct model.

Load the vector store from Day 2.

Define the RAG function.

Run Step 1 (single-turn) or Step 3 (persistent chat).

Conclusion
This assignment demonstrates a complete RAG application with:

Document retrieval using vector embeddings

Context-aware generation using Gemini

Multi-turn conversation support

Persistent chat history using a relational database

The three-step progression shows how a simple Q&A system evolves into a production-ready conversational RAG application with persistent memory.

Key Learning Outcomes
After completing this assignment, the learner should understand:

How to integrate a vector store with an LLM for RAG.

How to implement single-turn and multi-turn chat interfaces.

How to maintain conversation history in memory.

How to persist chat history using a relational database.

How to use Supabase as a backend for chat storage.

How to manage API keys and secrets in Colab.

How to evaluate RAG responses for accuracy and relevance.

How to handle model availability and versioning issues.