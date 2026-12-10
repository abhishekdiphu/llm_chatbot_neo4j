# Immigration Knowledge Graph Chatbot

An experimental chatbot for exploring the German Residence Act (*Aufenthaltsgesetz*, or AufenthG). It combines a Streamlit interface, a LangChain planner, an MCP server, and a Neo4j knowledge graph. It can search an English snapshot of the Act and fetch the German wording of an exact section from the federal NeuRIS pilot API.

## How it works

Streamlit passes the question and recent chat history to a local Qwen agent. The planner calls tools over MCP using streamable HTTP. Neo4j stores the legal graph, conversation history, saved preferences, and tool-call traces.

| Planner tool | Use it for | Source |
|---|---|---|
| `law_vector_search` | Find a provision by topic or meaning and generate an answer from the retrieved text | English AufenthG snapshot in Neo4j |
| `law_cypher_search` | Query sections, chapters, and citation relationships using generated Cypher | English AufenthG snapshot in Neo4j |
| `schema_lookup` | Inspect the live labels, properties, and relationship types | MCP resource `neo4j://schema` |
| `neuris_lookup` | Look up one exact AufenthG section, such as `18a` or `§ 18b` | German text from NeuRIS, with the version identifier and source URL |

The local English translation includes amendments through **8 May 2024** (`aufenthg-english-2024-05-08`). NeuRIS fetches the German version marked `InForce` when an exact lookup is requested. Check the source and version when comparing results across tools. The Cypher prompt currently asks for at most two rows for ordinary search results, so those results may be a preview.

![Immigration agent architecture diagram](architecures/immigration_agent_architecure.jpg)

## Knowledge graph

```text
(:LegalDocument)-[:HAS_CHAPTER]->(:Chapter)
(:Chapter)-[:HAS_SECTION]->(:Section)
(:Section)-[:HAS_PROVISION]->(:Provision:Chunk)
(:LegalDocument)-[:HAS_CHUNK]->(:Provision:Chunk)
(:Provision:Chunk)-[:NEXT_PROVISION]->(:Provision:Chunk)
(:Provision:Chunk)-[:CITES_SECTION]->(:Section)
```

Provision chunks carry section and subsection numbers, document order, source page ranges, statutory wording (`provision_text`), and text with section context (`retrieval_text`). Section numbers are strings such as `"18a"`. The `aufenthg_provision_embedding` vector index uses `Provision.legal_embedding`, **768 dimensions**, and **cosine similarity**.

## Local setup

You need Python, a running Neo4j instance with an `aufenthg` database, Apple Silicon with PyTorch MPS for the current model configuration, and an OpenAI-compatible embedding server. The local chat model is `Qwen/Qwen2.5-3B-Instruct`. The Cypher model is `neo4j/text-to-cypher-Gemma-3-4B-Instruct-2025.04.0`. The first run may download model weights from Hugging Face.

### 1. Prepare the Python environment

```bash
git clone https://github.com/abhishekdiphu/llm_chatbot_neo4j.git
cd llm_chatbot_neo4j
checkout deutsch_gesetz_V03
```

Run the server and Streamlit from the repository root in the same environment. The root `requirements.txt` pins LangChain 0.3, while the active planner uses the LangChain 1.x `create_agent` API. For a fresh environment, this command installs the runtime packages directly, using the LangChain versions found in the development environment:


Use your existing `neo4j` Conda environment if it already has these dependencies. The separate `mcp_server/pyproject.toml` declares Python 3.12 or later and lists a subset of the packages needed to run the full app.

### 2. Configure Neo4j and the embedding endpoint

Set your local values in `.streamlit/secrets.toml`. The retrieval tools read these settings, and `llm.py` requires the two `OPENAI_` entries during import even when the planner uses local models.

```toml
OPENAI_API_KEY = "your-api-key"
OPENAI_MODEL = "your-chat-model"

NEO4J_URI = "bolt://localhost:7687"
NEO4J_USERNAME = "neo4j"
NEO4J_PASSWORD = "your-password"
NEO4J_DATABASE = "aufenthg"

EMBEDDING_MODEL_NAME = "embeddinggemma-300m-GGUF:BF16"
LLAMA_EMBEDDING_BASE_URL = "http://localhost:8081/v1"
LLAMA_EMBEDDING_API_KEY = "not-needed"
```

The MCP server reads process environment variables for Neo4j-backed memory. Put these values in a local `.env` and load them before starting the server:

```dotenv
NEO4J_URI=bolt://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your-password
NEO4J_DATABASE=aufenthg
MCP_SERVER_URL=http://localhost:8000/mcp
```

`.streamlit/secrets.toml` is tracked in this checkout. Keep real credentials out of commits.

### 3. Start the embedding server

Run `llama-server` with your EmbeddingGemma GGUF file and leave it running:

```bash
llama-server \
  -m /path/to/embeddinggemma-300M-BF16.gguf \
  --embedding --pooling mean \
  -c 2048 -b 2048 -ub 2048 -np 1 --port 8081
```

The ingestion script calls `/v1/embeddings` and `/tokenize`. Use the same model for ingestion and query embeddings.

### 4. Import the Act and build the index

Create the `aufenthg` database before importing. Both scripts currently use development connection values in their source files. Review `GraphDatabaseInfo` in the [graph importer](dataset/build_aufenthg_graph.py) and `EmbeddingSettings` in the [embedding script](dataset/deutschland_gezetz/create_embedding_aufenthg.py) before running them. The embedding script prints its connection settings, including the configured password, so avoid sharing unredacted logs.

```bash
python -m dataset.build_aufenthg_graph
python -m dataset.deutschland_gezetz.create_embedding_aufenthg
```

The graph importer reads the bundled [`englisch_aufenthg.txt`](dataset/deutschland_gezetz/englisch_aufenthg.txt) by default. It builds the legal hierarchy and citation links. The embedding script creates the vector index and populates it from the provision chunks. The NeuRIS tool fetches the German XML on demand and uses no local XML import.



### start the embddeing model in 1st terminal :

```bash
llama-server \
  -m /path/to/embeddinggemma-300M-BF16.gguf \
  --embedding --pooling mean \
  -c 2048 -b 2048 -ub 2048 -np 1 --port 8081
```

### 5. Start MCP and Streamlit in 2nd terminal

Run the MCP server in one terminal with your Python environment active:

```bash
python -m mcp_server.main
```

From the repository root in another terminal, activate the same environment and run in 3rd terminal:

```bash
export MCP_SERVER_URL=http://localhost:8000/mcp
python -m streamlit run chatbot.py
```

