"""
Simple RAG System with Groq and In-Memory Documents
Uses sentence-transformers for embeddings and stores documents as text in code
"""

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from dotenv import load_dotenv
import numpy as np
import os

# Load environment variables
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found in environment variables")


class SimpleRAG:
    def __init__(self):
        """Initialize simple RAG system"""
        # LLM for generation
        self.llm = ChatGroq(
            model="llama-3.1-8b-instant",
            temperature=0,
            groq_api_key=GROQ_API_KEY
        )
        
        # Embedding model (free, runs locally)
        print("🔄 Loading embedding model...")
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        print("✅ Model loaded")
        
        # Document storage
        self.documents = []
        self.embeddings = []
    
    def add_documents(self, texts: list[str]):
        """Add documents to knowledge base"""
        print(f"📚 Adding {len(texts)} documents...")
        
        self.documents.extend(texts)
        
        # Create embeddings
        new_embeddings = self.embedding_model.encode(texts)
        self.embeddings.extend(new_embeddings)
        
        print(f"✅ Added {len(texts)} documents. Total: {len(self.documents)}")
    
    def retrieve(self, query: str, k: int = 3):
        """Find k most relevant documents"""
        if not self.documents:
            raise ValueError("No documents in the knowledge base")
        
        # Get query embedding
        query_embedding = self.embedding_model.encode([query])
        
        # Calculate similarity with all documents
        similarities = cosine_similarity(query_embedding, self.embeddings)[0]
        
        # Get top-k indices
        top_k = min(k, len(self.documents))
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        # Return documents and their scores
        results = [(self.documents[i], similarities[i]) for i in top_indices]
        return results
    
    def answer_question(self, question: str, k: int = 3) -> str:
        """
        Answer question using RAG
        
        Args:
            question: User's question
            k: Number of documents to retrieve
        
        Returns:
            str: System's answer
        """
        print(f"\n🔍 Searching for: {question}")
        
        # Retrieval: find relevant documents
        relevant_docs = self.retrieve(question, k=k)
        
        # Build context from found documents
        context_parts = []
        for i, (doc, score) in enumerate(relevant_docs, 1):
            context_parts.append(f"Document {i} (relevance: {score:.2f}):\n{doc}")
        
        context = "\n\n".join(context_parts)
        
        print(f"📄 Found {len(relevant_docs)} relevant documents")
        
        # Generation: create prompt
        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a helpful assistant. Use the provided context to answer questions accurately. If the answer is not in the context, say so clearly."),
            ("human", """Context:
{context}

Question: {question}

Answer:""")
        ])
        
        # Create chain
        chain = prompt | self.llm | StrOutputParser()
        
        # Get answer
        answer = chain.invoke({
            "context": context,
            "question": question
        })
        
        return answer


# Usage example
if __name__ == "__main__":
    # Create RAG system
    rag = SimpleRAG()
    
    # Add documents to knowledge base (text stored in code)
    documents = [
        """Python is a high-level, interpreted programming language created by Guido van Rossum. 
        It was first released in 1991. Python emphasizes code readability with its notable use of 
        significant indentation. It supports multiple programming paradigms including structured, 
        object-oriented, and functional programming.""",
        
        """RAG (Retrieval-Augmented Generation) is an AI architecture that combines information 
        retrieval with text generation. The system first searches for relevant documents in a 
        knowledge base, then uses those documents as context to generate accurate answers. 
        This approach reduces hallucinations and allows LLMs to access up-to-date information.""",
        
        """A circle contains 360 degrees. This is a fundamental concept in geometry and mathematics. 
        The 360-degree system dates back to ancient Babylonian mathematics. A degree is 1/360 of 
        a complete rotation around a point. Right angles measure 90 degrees, straight angles measure 
        180 degrees.""",
        
        """Groq is a company that developed specialized LPU (Language Processing Unit) chips 
        for accelerating large language models. Their technology provides extremely fast inference 
        speeds for models like Llama. Groq's API offers developers access to fast LLM inference 
        with low latency.""",
        
        """LangChain is a framework for developing applications powered by language models. 
        It was created to help developers build LLM applications more easily. LangChain provides 
        tools for RAG systems, agents, chains, and memory. It supports multiple LLM providers 
        including OpenAI, Anthropic, and Groq.""",
        
        """The Pythagorean theorem is a fundamental principle in geometry. It states that in a 
        right-angled triangle, the square of the length of the hypotenuse equals the sum of 
        squares of the other two sides. The formula is: a² + b² = c², where c is the hypotenuse. 
        This theorem was known to ancient civilizations including the Babylonians and Indians.""",
        
        """Machine Learning is a subset of artificial intelligence that enables systems to learn 
        and improve from experience without being explicitly programmed. It focuses on developing 
        computer programs that can access data and use it to learn for themselves. Common types 
        include supervised learning, unsupervised learning, and reinforcement learning.""",
        
        """Vector databases are specialized databases designed to store and query high-dimensional 
        vectors efficiently. They are essential for RAG systems, as they enable fast similarity 
        search over embeddings. Popular vector databases include ChromaDB, Pinecone, Weaviate, 
        and FAISS. They use techniques like approximate nearest neighbor search.""",
    ]
    
    rag.add_documents(documents)
    
    # Use the system
    print("="*60)
    print("AI Assistant with RAG")
    print("="*60)
    
    # Test questions
    questions = [
        "How many degrees are in a circle?",
        "What is RAG?",
        "Who created Python?",
        "Tell me about Groq",
        "What is the Pythagorean theorem?",
    ]
    
    for question in questions:
        answer = rag.answer_question(question)
        print(f"\n❓ Question: {question}")
        print(f"\n✅ Answer:\n{answer}")
        print("\n" + "-"*60)