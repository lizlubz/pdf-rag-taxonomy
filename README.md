# PDF RAG + Taxonomy System

An AI-powered document management system that combines Retrieval-Augmented Generation (RAG) with automatic taxonomy generation.

## Features

- 📄 **PDF Processing** - Extract and index content from PDF documents
- 🧠 **Semantic Search** - Find relevant information using AI embeddings
- 📁 **Auto-Categorization** - Automatically organize documents into topics
- 🔍 **Category Filtering** - Search within specific document categories
- 💬 **AI Answers** - Generate natural language answers using Claude

## Installation

### Prerequisites
- Python 3.12+
- pip

### Setup

1. Clone the repository
```bash
git clone <your-repo-url>
cd pdf-rag-system
```

2. Create virtual environment
```bash
python3.12 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies
```bash
pip install -r requirements.txt
```

4. (Optional) Set up Claude API
```bash
export ANTHROPIC_API_KEY='your-api-key-here'
```

## Usage

### Index PDFs
```bash
# Create pdfs directory and add your PDF files
mkdir pdfs
cp /path/to/your/*.pdf pdfs/

# Index and auto-categorize
python3 rag_taxonomy.py index --pdf-dir ./pdfs
```

### View Taxonomy
```bash
python3 rag_taxonomy.py taxonomy
```

### Query Documents
```bash
# Search all documents
python3 rag_taxonomy.py query "What is machine learning?"

# Search within a category
python3 rag_taxonomy.py query "Explain neural networks" --category "AI & Machine & Learning"
```

## Project Structure
```
pdf-rag-system/
├── rag_taxonomy.py       # Main application
├── requirements.txt      # Python dependencies
├── README.md            # Documentation
├── .gitignore           # Git ignore rules
├── pdfs/                # Your PDF files (not tracked)
└── vector_db/           # Vector database (not tracked)
```

## How It Works

1. **PDF Processing** - Extracts text and splits into chunks
2. **Embedding** - Converts text to semantic vectors
3. **Clustering** - Groups similar documents automatically
4. **Storage** - Saves vectors in local database
5. **Retrieval** - Finds relevant chunks for queries
6. **Generation** - Uses Claude to generate answers

## Technologies

- **PyPDF2** - PDF text extraction
- **sentence-transformers** - Semantic embeddings
- **scikit-learn** - Document clustering
- **Anthropic Claude** - AI-powered answers
- **NumPy** - Vector operations

## License

MIT License - feel free to use and modify!

## Contributing

Pull requests welcome! Please ensure your code follows the existing style.
