# LightRAG + ArangoDB: Multi-Hop Reasoning with Knowledge Graphs

A complete implementation of [LightRAG](https://github.com/HKUDS/LightRAG) using ArangoDB as the storage backend, demonstrating how knowledge graphs enable multi-hop reasoning that traditional RAG systems cannot achieve.

## 🎯 What This Project Demonstrates

**Traditional RAG** retrieves documents based on vector similarity alone. It struggles with questions that require connecting information across multiple documents.

**LightRAG + ArangoDB** builds a knowledge graph from your documents, enabling:
- **Multi-hop reasoning**: Answer questions that require traversing relationships between entities
- **Better context retrieval**: Find relevant information through graph connections, not just semantic similarity
- **Unified storage**: Documents, embeddings, and relationships all stored in ArangoDB

## 🚀 Quick Start

### Prerequisites

- Docker & Docker Compose
- OpenAI API key (for embeddings and LLM)

### 1. Clone and Configure

```bash
git clone https://github.com/YOUR_USERNAME/lightrag-arangodb.git
cd lightrag-arangodb

# Create environment file
cp .env.example .env

# Add your OpenAI API key to .env
nano .env
```

### 2. Start Services

```bash
# Start ArangoDB and the LightRAG container
docker compose up -d --build

# Create the lightrag database
docker exec arangodb-single arangosh \
  --server.password openSesame \
  --javascript.execute-string "db._createDatabase('lightrag');"
```

### 3. Run the Multi-Hop Demo

```bash
docker exec lightrag-app python multi_hop_demo.py
```

## 📊 Understanding Multi-Hop Reasoning

The `multi_hop_demo.py` uses New York Knicks history to demonstrate multi-hop queries:

### Example: Information Spread Across Documents

**Document 1:** "Willis Reed was coached by Red Holzman during the championship years."

**Document 2:** "Red Holzman was inducted into the Basketball Hall of Fame in 1986."

**Query:** "When was the coach who led Willis Reed to championships inducted into the Hall of Fame?"

**Reasoning Path:** `Willis Reed → Red Holzman → Hall of Fame 1986`

A traditional vector search might not connect these documents, but the knowledge graph traverses:
1. Find "Willis Reed" entity
2. Follow relationship to "Red Holzman" (coach)
3. Find "Hall of Fame 1986" connected to Holzman

## 📁 Project Structure

```
├── arangodb_impl.py      # ArangoDB storage implementations for LightRAG
├── demo.py               # Basic demo with sample documents
├── multi_hop_demo.py     # Multi-hop reasoning demonstration
├── docker-compose.yml    # Docker services configuration
├── Dockerfile            # LightRAG container build
├── requirements.txt      # Python dependencies
└── .env.example          # Environment template
```

## 🔧 Storage Implementations

This project implements all four LightRAG storage backends for ArangoDB:

| Storage Type | Class | Purpose |
|-------------|-------|---------|
| **Graph** | `ArangoDBStorage` | Entity nodes and relationship edges |
| **KV** | `ArangoDBKVStorage` | Document chunks and metadata |
| **Vector** | `ArangoDBVectorStorage` | Embeddings for semantic search |
| **Doc Status** | `ArangoDBDocStatusStorage` | Document processing tracking |

## 🔍 Query Modes

LightRAG supports different query modes:

```python
from lightrag import LightRAG, QueryParam

# Vector-only search (like traditional RAG)
result = await rag.aquery(query, param=QueryParam(mode="naive"))

# Knowledge graph + vector search (multi-hop reasoning)
result = await rag.aquery(query, param=QueryParam(mode="hybrid"))
```

## 🌐 Accessing ArangoDB

Once running, access the ArangoDB web interface:

- **URL:** http://localhost:8530
- **Username:** root
- **Password:** openSesame
- **Database:** lightrag

Explore the knowledge graph visually to see entities and their relationships!

## 📝 Configuration

### Environment Variables

```bash
# Required
OPENAI_API_KEY=sk-your-key-here

# ArangoDB (defaults work with docker-compose)
ARANGO_HOST=http://arangodb:8529
ARANGO_USERNAME=root
ARANGO_PASSWORD=openSesame
ARANGO_DATABASE=lightrag
```

## 🧪 Running Tests

```bash
# Test all storage implementations
docker exec lightrag-app python tests/test_all_arangodb_storages.py

# Performance benchmarks
docker exec lightrag-app python tests/test_queries.py
```

## 📚 Learn More

- **LightRAG Paper:** [LightRAG: Simple and Fast Retrieval-Augmented Generation](https://arxiv.org/abs/2410.05779)
- **LightRAG GitHub:** [HKUDS/LightRAG](https://github.com/HKUDS/LightRAG)
- **ArangoDB Docs:** [arangodb.com/docs](https://www.arangodb.com/docs/)

## 📄 License

MIT License - feel free to use this for your own projects!

---

*Built with ❤️ using LightRAG and ArangoDB*
