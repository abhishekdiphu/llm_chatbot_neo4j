#!/usr/bin/env python3
"""Embed existing Residence Act provisions using the project's llama-server."""

import argparse
import hashlib
import math
import os
from pathlib import Path

import requests
from dotenv import load_dotenv
from neo4j import GraphDatabase
from neo4j.exceptions import Neo4jError, DriverError


class EmbeddingSettings:
    def __init__(self):
        self.DOCUMENT_ID = "aufenthg-english-2024-05-08"
        self.INDEX_NAME = "aufenthg_provision_embedding"
        self.NEO4J_PASSWORD = "password"
        self.NEO4J_USERNAME = "neo4j"
        self.NEO4J_URI = "bolt://localhost:7687"
        

class CypherQueries:
    def __init__(self):
        self.FETCH = """
                    MATCH (:LegalDocument {document_id: $document_id})-[:HAS_CHUNK]->(p:Provision:Chunk)
                    WITH DISTINCT p, coalesce(p.retrieval_text, p.text) AS text
                    WHERE text IS NOT NULL AND trim(text) <> ''
                    RETURN p.chunk_id AS chunk_id, text, p.legal_embedding_key AS embedding_key,
                        size(p.legal_embedding) AS dimensions
                    ORDER BY p.sequence_index
                    """


        self.SAVE = """
                    UNWIND $rows AS row
                    MATCH (p:Provision:Chunk {document_id: $document_id, chunk_id: row.chunk_id})
                    WHERE coalesce(p.retrieval_text, p.text) = row.text
                    SET p.legal_embedding = row.vector,
                        p.legal_embedding_key = row.embedding_key,
                        p.legal_embedding_model = $model
                    RETURN count(p) AS saved
                    """


class Embedder:
    def __init__(self, http, url, model, dimensions, max_tokens):
        self.http = http
        self.url = ("http://127.0.0.1:8081/v1/embeddings").rstrip("/")
        self.tokenize_url = self.url.removesuffix("/v1/embeddings") + "/tokenize"
        self.model = model
        self.dimensions = dimensions
        self.max_tokens = max_tokens
        self.embed_settings = EmbeddingSettings()
        self.cypher_queries = CypherQueries()

    def post(self, url, payload):
        response = self.http.post(url, json=payload, timeout=120)
        response.raise_for_status()
        return response.json()

    def passages(self, text):
        tokens = self.post(self.tokenize_url, {"content": text, "add_special": True})["tokens"]
        if len(tokens) <= self.max_tokens:
            return [text]
        middle = len(text) // 2
        split = text.rfind(" ", 0, middle)
        if split <= 0:
            split = middle
        if not 0 < split < len(text):
            raise ValueError("A provision could not be split to fit the model.")
        return self.passages(text[:split].rstrip()) + self.passages(text[split:].lstrip())

    def vectors(self, texts):
        data = self.post(self.url, {
            "model": self.model,
            "input": texts,
            "encoding_format": "float",
        })["data"]


        data = sorted(data, key=lambda item: item["index"])
        if [item["index"] for item in data] != list(range(len(texts))):
            raise ValueError("The embedding server returned unexpected vector indexes.")

        
        vectors = [item["embedding"] for item in data]

        for vector in vectors:
            if len(vector) != self.dimensions or any(not math.isfinite(x) for x in vector):
                raise ValueError(f"Expected {self.dimensions} finite values per vector.")
            if not any(vector):
                raise ValueError("The embedding server returned a zero vector.")
        return vectors

    def embed(self, texts, batch_size):
        passages = [self.passages(text) for text in texts]
        flat = [part for parts in passages for part in parts]
        vectors = []
        for start in range(0, len(flat), batch_size):
            vectors.extend(self.vectors(flat[start:start + batch_size]))

        offset = 0
        for parts in passages:
            end = offset + len(parts)
            if len(parts) == 1:
                yield vectors[offset]
            else:
                # Combine passages so every part contributes to the provision vector.
                combined = [sum(values) for values in zip(*vectors[offset:end])]
                norm = math.hypot(*combined)
                if norm == 0:
                    raise ValueError("The combined provision vector has zero length.")
                yield [value / norm for value in combined]
            offset = end


    def save_batch(self, tx, rows, model):
        result = tx.run(self.cypher_queries.SAVE, rows=rows, model=model, 
                        document_id=self.embed_settings.DOCUMENT_ID).single(strict=True)
        if result["saved"] != len(rows):
            raise ValueError("Provision text changed during embedding. Rerun to use the current text.")
    

    def main(self):
        load_dotenv(Path(__file__).resolve().parents[1] / ".env")
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--database", default=os.getenv("AUFENTHG_NEO4J_DATABASE", "aufenthg"))
        parser.add_argument("--batch-size", type=int, default=8)
        parser.add_argument("--max-tokens", type=int, default=2000)
        args = parser.parse_args()

        self.database = "aufenthg"
        self.dimensions = 768
        self.max_tokens =2000
        self.model = "embeddinggemma-300m-GGUF:BF16"
        self.password = self.embed_settings.NEO4J_PASSWORD
        self.uri = self.embed_settings.NEO4J_URI
        self.username = self.embed_settings.NEO4J_USERNAME
        self.batch_size = args.batch_size
        
        if not self.url.endswith("/v1/embeddings"):
            parser.error("LLAMA_EMBEDDING_URL must point to llama-server's /v1/embeddings endpoint.")

        print(f"all the settings:| {self.url} | {self.model} | {self.dimensions} | {self.max_tokens}\
                 | {self.uri} | {self.username} | {self.password}")



   

        try:
            with GraphDatabase.driver(self.uri, auth=(self.username, self.password)) as driver, requests.Session() as http:
                if api_key := os.getenv("LLAMA_EMBEDDING_API_KEY"):
                    http.headers["Authorization"] = f"Bearer {api_key}"
                #embedder = Embedder(http, url, model, dimensions, args.max_tokens)
                self.http = http
                with driver.session(database=self.database) as session:
                    records = session.execute_read(
                        lambda tx: tx.run(self.cypher_queries.FETCH, document_id=self.embed_settings.DOCUMENT_ID).data()
                    )
                    if not records:
                        parser.error(f"No Residence Act provisions found in '{self.database}'. Import the graph first.")

                    pending = []
                    for row in records:
                        key = hashlib.sha256(
                            f"v1\0{self.model}\0{self.dimensions}\0{self.max_tokens}\0{row['text']}".encode("utf-8")
                        ).hexdigest()
                        if row["embedding_key"] != key or row["dimensions"] != self.dimensions:
                            row["embedding_key"] = key
                            pending.append(row)

                    print(f"{len(records)} provisions in {self.database}. {len(pending)} to embed.", flush=True)
                    session.run(f"""
                        CREATE VECTOR INDEX {self.embed_settings.INDEX_NAME} IF NOT EXISTS
                        FOR (p:Provision) ON (p.legal_embedding)
                        OPTIONS {{indexConfig: {{
                            `vector.dimensions`: {self.dimensions},
                            `vector.similarity_function`: 'cosine'
                        }}}}
                    """).consume()

                    index = session.run("""
                        SHOW VECTOR INDEXES YIELD name, labelsOrTypes, properties, options
                        WHERE name = $name
                        RETURN labelsOrTypes, properties, options
                    """, name=self.embed_settings.INDEX_NAME).single()


                    if (index is None or index["labelsOrTypes"] != ["Provision"]
                            or index["properties"] != ["legal_embedding"]
                            or index["options"]["indexConfig"].get("vector.dimensions") != self.dimensions
                            or index["options"]["indexConfig"].get("vector.similarity_function", "").lower() != "cosine"):
                        raise ValueError(f"Existing vector index '{self.embed_settings.INDEX_NAME}' has an incompatible configuration.")

                    for start in range(0, len(pending), self.batch_size):
                        rows = pending[start:start + self.batch_size]
                        vectors = self.embed([row["text"] for row in rows], self.batch_size)
                        for row, vector in zip(rows, vectors, strict=True):
                            row["vector"] = vector
                        session.execute_write(self.save_batch, rows, self.model)
                        saved = start + len(rows)
                        if start == 0 or saved == len(pending) or start // self.batch_size % 10 == 0:
                            print(f"Saved {saved}/{len(pending)} provision embeddings.", flush=True)
                    session.run("CALL db.awaitIndex($name, 120)", name=self.embed_settings.INDEX_NAME).consume()
        except (requests.RequestException, Neo4jError, DriverError, ValueError, KeyError) as exc:
            parser.exit(1, f"Embedding failed: {exc}\n")

        print(f"Vector index ready: {self.embed_settings.INDEX_NAME}")


if __name__ == "__main__":
    embedder = Embedder(None, None, None, None, None)
    embedder.main()
