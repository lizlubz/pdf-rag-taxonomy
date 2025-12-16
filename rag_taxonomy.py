#!/usr/bin/env python3
"""
RAG + Taxonomy Hybrid System

Combines semantic search with automatic document organization:
1. Index PDFs into searchable chunks
2. Automatically cluster into taxonomies
3. Search within specific categories
4. Visualize document relationships

Usage:
    # Index and auto-organize PDFs
    python rag_taxonomy.py index --pdf-dir ./pdfs
    
    # Show taxonomy
    python rag_taxonomy.py taxonomy
    
    # Search all documents
    python rag_taxonomy.py query "What is machine learning?"
    
    # Search within a category
    python rag_taxonomy.py query "What is machine learning?" --category "AI & Technology"
"""

import os
import re
import json
import pickle
from pathlib import Path
from typing import List, Dict, Tuple
from collections import defaultdict, Counter
import argparse
import numpy as np

from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score

try:
    import anthropic
    CLAUDE_AVAILABLE = True
except ImportError:
    CLAUDE_AVAILABLE = False


class PDFProcessor:
    """Handles PDF text extraction and chunking"""
    
    def __init__(self, chunk_size=500, chunk_overlap=50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """Extract all text from a PDF file"""
        try:
            reader = PdfReader(pdf_path)
            text = ""
            for page_num, page in enumerate(reader.pages):
                page_text = page.extract_text()
                text += f"\n{page_text}"
            return text
        except Exception as e:
            print(f"Error reading {pdf_path}: {e}")
            return ""
    
    def clean_text(self, text: str) -> str:
        """Clean extracted text"""
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'[^\w\s.,!?;:()\-\'\"]+', '', text)
        return text.strip()
    
    def chunk_text(self, text: str) -> List[Dict[str, any]]:
        """Split text into overlapping chunks"""
        words = text.split()
        chunks = []
        
        for i in range(0, len(words), self.chunk_size - self.chunk_overlap):
            chunk_words = words[i:i + self.chunk_size]
            chunk_text = ' '.join(chunk_words)
            
            chunks.append({
                'text': chunk_text,
                'start_idx': i,
                'end_idx': i + len(chunk_words)
            })
        
        return chunks
    
    def process_pdf(self, pdf_path: str) -> Tuple[str, List[Dict[str, any]]]:
        """Process PDF and return full text + chunks"""
        print(f"Processing: {Path(pdf_path).name}")
        
        raw_text = self.extract_text_from_pdf(pdf_path)
        if not raw_text:
            return "", []
        
        clean_text = self.clean_text(raw_text)
        chunks = self.chunk_text(clean_text)
        
        for chunk in chunks:
            chunk['source'] = pdf_path
            chunk['filename'] = Path(pdf_path).name
        
        print(f"  Created {len(chunks)} chunks")
        return clean_text, chunks


class VectorStore:
    """Simple numpy-based vector store"""
    
    def __init__(self, persist_directory="./vector_db"):
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(exist_ok=True)
        
        self.embeddings_file = self.persist_directory / "embeddings.npy"
        self.metadata_file = self.persist_directory / "metadata.pkl"
        self.texts_file = self.persist_directory / "texts.pkl"
        
        print("Loading embedding model...")
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        
        self.embeddings = None
        self.metadata = []
        self.texts = []
        self._load_data()
    
    def _load_data(self):
        """Load existing vector store data"""
        if self.embeddings_file.exists():
            self.embeddings = np.load(str(self.embeddings_file))
            with open(self.metadata_file, 'rb') as f:
                self.metadata = pickle.load(f)
            with open(self.texts_file, 'rb') as f:
                self.texts = pickle.load(f)
            print(f"Loaded existing vector store with {len(self.texts)} chunks")
    
    def _save_data(self):
        """Save vector store data"""
        if self.embeddings is not None:
            np.save(str(self.embeddings_file), self.embeddings)
            with open(self.metadata_file, 'wb') as f:
                pickle.dump(self.metadata, f)
            with open(self.texts_file, 'wb') as f:
                pickle.dump(self.texts, f)
    
    def embed_text(self, texts: List[str]) -> np.ndarray:
        """Convert texts to embeddings"""
        if isinstance(texts, str):
            texts = [texts]
        embeddings = self.embedding_model.encode(texts, show_progress_bar=len(texts) > 10)
        return embeddings
    
    def add_documents(self, chunks: List[Dict[str, any]]):
        """Add document chunks to vector store"""
        if not chunks:
            return
        
        texts = [chunk['text'] for chunk in chunks]
        new_embeddings = self.embed_text(texts)
        
        if self.embeddings is None:
            self.embeddings = new_embeddings
        else:
            self.embeddings = np.vstack([self.embeddings, new_embeddings])
        
        for chunk in chunks:
            self.metadata.append({
                'source': chunk['source'],
                'filename': chunk['filename'],
                'start_idx': chunk['start_idx'],
                'end_idx': chunk['end_idx'],
                'category': chunk.get('category', 'Uncategorized')
            })
            self.texts.append(chunk['text'])
        
        self._save_data()
    
    def cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Calculate cosine similarity"""
        a_norm = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8)
        b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-8)
        return np.dot(a_norm, b_norm.T)
    
    def search(self, query: str, n_results: int = 5, category_filter: str = None) -> Dict:
        """Search for relevant chunks, optionally filtered by category"""
        if self.embeddings is None or len(self.embeddings) == 0:
            return {'documents': [[]], 'metadatas': [[]], 'distances': [[]]}
        
        # Filter by category if specified
        if category_filter:
            indices = [i for i, meta in enumerate(self.metadata) 
                      if meta.get('category') == category_filter]
            if not indices:
                print(f"No documents found in category: {category_filter}")
                return {'documents': [[]], 'metadatas': [[]], 'distances': [[]]}
            
            filtered_embeddings = self.embeddings[indices]
            query_embedding = self.embed_text([query])
            similarities = self.cosine_similarity(query_embedding, filtered_embeddings)[0]
            
            top_indices_in_filtered = np.argsort(similarities)[-n_results:][::-1]
            top_indices = [indices[i] for i in top_indices_in_filtered]
        else:
            query_embedding = self.embed_text([query])
            similarities = self.cosine_similarity(query_embedding, self.embeddings)[0]
            top_indices = np.argsort(similarities)[-n_results:][::-1]
        
        results = {
            'documents': [[self.texts[i] for i in top_indices]],
            'metadatas': [[self.metadata[i] for i in top_indices]],
            'distances': [[1 - similarities[i] if category_filter is None 
                          else 1 - similarities[np.where(np.array(indices) == i)[0][0]] 
                          for i in top_indices]]
        }
        
        return results


class TaxonomyEngine:
    """Automatic document categorization using clustering"""
    
    def __init__(self, embedding_model):
        self.embedding_model = embedding_model
    
    def extract_keywords(self, text: str, top_n: int = 5) -> List[str]:
        """Extract simple keywords from text"""
        words = re.findall(r'\b[a-z]{4,}\b', text.lower())
        
        # Common stop words to filter
        stop_words = {'that', 'this', 'with', 'from', 'have', 'been', 'were', 
                     'their', 'there', 'what', 'which', 'will', 'would', 'could',
                     'about', 'after', 'before', 'being', 'between', 'into'}
        
        words = [w for w in words if w not in stop_words]
        word_freq = Counter(words)
        return [w for w, c in word_freq.most_common(top_n)]
    
    def categorize_documents(self, documents: List[Dict], n_clusters: int = None) -> Dict:
        """Cluster documents and assign categories"""
        if not documents:
            return {}
        
        print("\nGenerating document taxonomy...")
        
        # Create document-level embeddings (average of chunks)
        doc_texts = {}
        for doc in documents:
            filename = doc['filename']
            if filename not in doc_texts:
                doc_texts[filename] = []
            doc_texts[filename].append(doc['full_text'])
        
        # Get unique documents
        unique_docs = list(doc_texts.keys())
        
        # Handle single document case
        if len(unique_docs) == 1:
            print("Only 1 document found - creating single category")
            keywords = self.extract_keywords(doc_texts[unique_docs[0]][0], top_n=3)
            category_name = " & ".join([kw.title() for kw in keywords])
            return {category_name: unique_docs}
        
        doc_embeddings = []
        
        print("Creating document embeddings...")
        for filename in unique_docs:
            # Use first part of text for document representation
            text = doc_texts[filename][0][:2000]
            embedding = self.embedding_model.encode([text])[0]
            doc_embeddings.append(embedding)
        
        doc_embeddings = np.array(doc_embeddings)
        
        # Determine optimal clusters
        if n_clusters is None:
            n_clusters = self._find_optimal_clusters(doc_embeddings)
        
        # Cluster documents
        print(f"Clustering into {n_clusters} categories...")
        clusterer = AgglomerativeClustering(n_clusters=n_clusters)
        labels = clusterer.fit_predict(doc_embeddings)
        
        # Organize by category
        categories = defaultdict(list)
        for filename, label in zip(unique_docs, labels):
            categories[label].append({
                'filename': filename,
                'text': doc_texts[filename][0]
            })
        
        # Generate category names
        named_categories = {}
        for cat_id, docs in categories.items():
            all_keywords = []
            for doc in docs:
                keywords = self.extract_keywords(doc['text'], top_n=5)
                all_keywords.extend(keywords)
            
            most_common = Counter(all_keywords).most_common(3)
            category_name = " & ".join([kw.title() for kw, count in most_common])
            named_categories[category_name] = [doc['filename'] for doc in docs]
        
        return named_categories
    
    def _find_optimal_clusters(self, embeddings: np.ndarray) -> int:
        """Find optimal number of clusters"""
        n_samples = len(embeddings)
        
        # Need at least 2 samples to cluster
        if n_samples < 2:
            return 1
        
        max_clusters = min(10, n_samples - 1)
        min_clusters = min(2, n_samples - 1)
        
        if max_clusters < min_clusters or max_clusters < 2:
            return max(1, min_clusters)
        
        best_score = -1
        best_n = min_clusters
        
        for n in range(min_clusters, max_clusters + 1):
            clusterer = AgglomerativeClustering(n_clusters=n)
            labels = clusterer.fit_predict(embeddings)
            
            if len(set(labels)) > 1:
                score = silhouette_score(embeddings, labels)
                if score > best_score:
                    best_score = score
                    best_n = n
        
        return best_n


class HybridRAGSystem:
    """Combined RAG + Taxonomy System"""
    
    def __init__(self, api_key: str = None):
        self.pdf_processor = PDFProcessor(chunk_size=500, chunk_overlap=50)
        self.vector_store = VectorStore()
        self.taxonomy_engine = TaxonomyEngine(self.vector_store.embedding_model)
        self.taxonomy = {}
        self.doc_category_map = {}
        
        self._load_taxonomy()
        
        if api_key and CLAUDE_AVAILABLE:
            self.claude_client = anthropic.Anthropic(api_key=api_key)
            self.use_claude = True
        else:
            self.use_claude = False
    
    def _load_taxonomy(self):
        """Load saved taxonomy"""
        taxonomy_file = Path("./vector_db/taxonomy.json")
        if taxonomy_file.exists():
            with open(taxonomy_file, 'r') as f:
                data = json.load(f)
                self.taxonomy = data.get('categories', {})
                self.doc_category_map = data.get('doc_category_map', {})
            print(f"Loaded taxonomy with {len(self.taxonomy)} categories")
    
    def _save_taxonomy(self):
        """Save taxonomy"""
        taxonomy_file = Path("./vector_db/taxonomy.json")
        with open(taxonomy_file, 'w') as f:
            json.dump({
                'categories': self.taxonomy,
                'doc_category_map': self.doc_category_map
            }, f, indent=2)
    
    def index_pdfs(self, pdf_dir: str):
        """Index PDFs and generate taxonomy"""
        pdf_dir = Path(pdf_dir)
        
        if not pdf_dir.exists():
            print(f"Error: Directory {pdf_dir} does not exist")
            return
        
        pdf_files = list(pdf_dir.glob("*.pdf"))
        
        if not pdf_files:
            print(f"No PDF files found in {pdf_dir}")
            return
        
        print(f"\nIndexing {len(pdf_files)} PDF files...")
        print("="*60)
        
        # Process all PDFs
        all_documents = []
        for pdf_file in pdf_files:
            full_text, chunks = self.pdf_processor.process_pdf(str(pdf_file))
            if chunks:
                all_documents.append({
                    'filename': Path(pdf_file).name,
                    'full_text': full_text,
                    'chunks': chunks
                })
        
        # Generate taxonomy
        self.taxonomy = self.taxonomy_engine.categorize_documents(all_documents)
        
        # Create document -> category mapping
        self.doc_category_map = {}
        for category, filenames in self.taxonomy.items():
            for filename in filenames:
                self.doc_category_map[filename] = category
        
        # Add category info to chunks and index
        total_chunks = 0
        for doc in all_documents:
            category = self.doc_category_map.get(doc['filename'], 'Uncategorized')
            for chunk in doc['chunks']:
                chunk['category'] = category
            self.vector_store.add_documents(doc['chunks'])
            total_chunks += len(doc['chunks'])
        
        self._save_taxonomy()
        
        print("="*60)
        print(f"✓ Indexed {len(pdf_files)} PDFs ({total_chunks} chunks)")
        print(f"✓ Organized into {len(self.taxonomy)} categories")
    
    def show_taxonomy(self):
        """Display the document taxonomy"""
        if not self.taxonomy:
            print("No taxonomy generated yet. Run 'index' first.")
            return
        
        print("\n" + "="*60)
        print("DOCUMENT TAXONOMY")
        print("="*60)
        
        for category, filenames in sorted(self.taxonomy.items()):
            print(f"\n📁 {category}")
            print(f"   Documents: {len(filenames)}")
            for filename in filenames:
                print(f"   • {filename}")
    
    def query(self, question: str, n_results: int = 5, category: str = None):
        """Query with optional category filtering"""
        print(f"\nQuestion: {question}")
        if category:
            print(f"Category Filter: {category}")
        print("="*60)
        
        results = self.vector_store.search(question, n_results, category)
        
        if not results['documents'][0]:
            msg = "No relevant documents found."
            if category:
                msg += f" Try searching without the category filter."
            print(msg)
            return
        
        documents = results['documents'][0]
        metadatas = results['metadatas'][0]
        distances = results['distances'][0]
        
        print(f"Found {len(documents)} relevant chunks\n")
        
        print("Retrieved Context:")
        print("-"*60)
        for i, (doc, meta, dist) in enumerate(zip(documents, metadatas, distances), 1):
            cat = meta.get('category', 'Uncategorized')
            print(f"\n[{i}] {meta['filename']} | Category: {cat} | Similarity: {1-dist:.3f}")
            print(f"{doc[:200]}...")
        
        if self.use_claude:
            print("\n" + "="*60)
            print("Generating answer with Claude...")
            answer = self._generate_answer(question, documents, metadatas)
            print("\n" + "="*60)
            print("ANSWER:")
            print("="*60)
            print(answer)


    def _generate_answer(self, question: str, contexts: List[str], metadatas: List[Dict]) -> str:
        """Generate answer using Claude"""
        combined_context = "\n\n".join([
            f"From {meta['filename']} (Category: {meta.get('category', 'Unknown')}):\n{ctx}" 
            for ctx, meta in zip(contexts, metadatas)
        ])
        
        prompt = f"""Based on the following context from PDF documents, please answer the question.

Context:
{combined_context}

Question: {question}

Provide a clear answer based on the context. Mention which documents support your answer."""
        
        try:
            response = self.claude_client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=1000,
                messages=[{"role": "user", "content": prompt}]
            )
            return response.content[0].text
        except Exception as e:
            return f"Error: {e}"


def main():
    parser = argparse.ArgumentParser(description="RAG + Taxonomy Hybrid System")
    subparsers = parser.add_subparsers(dest='command', help='Commands')
    
    index_parser = subparsers.add_parser('index', help='Index PDFs and generate taxonomy')
    index_parser.add_argument('--pdf-dir', default='./pdfs', help='PDF directory')
    
    taxonomy_parser = subparsers.add_parser('taxonomy', help='Show document taxonomy')
    
    query_parser = subparsers.add_parser('query', help='Query documents')
    query_parser.add_argument('question', help='Question to ask')
    query_parser.add_argument('--category', help='Filter by category')
    query_parser.add_argument('--n-results', type=int, default=5, help='Number of results')
    
    args = parser.parse_args()
    
    api_key = os.environ.get('ANTHROPIC_API_KEY')
    system = HybridRAGSystem(api_key=api_key)
    
    if args.command == 'index':
        system.index_pdfs(args.pdf_dir)
        system.show_taxonomy()
    
    elif args.command == 'taxonomy':
        system.show_taxonomy()
    
    elif args.command == 'query':
        system.query(args.question, args.n_results, args.category)
    
    else:
        parser.print_help()


if __name__ == "__main__":
    main()