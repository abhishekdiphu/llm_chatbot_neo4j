import streamlit as st

from llm import vector_llm, embeddings
from graph import graph

from langchain_neo4j import Neo4jVector
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain

class VectorTool(): 
    def __init__(self, graph=graph, embeddings=embeddings):
        
        self.graph = graph
        self.embeddings = embeddings

        self.LAW_RETRIEVAL_QUERY = """
                                MATCH (law:LegalDocument)-[:HAS_CHUNK]->(node)
                                WHERE law.document_id = 'aufenthg-english-2024-05-08'
                                RETURN
                                    coalesce(node.retrieval_text, node.text) AS text,
                                    score,
                                    {
                                        document: law.short_title,
                                        abbreviation: law.abbreviation,
                                        version_note: law.version_note,
                                        section_number: node.section_number,
                                        section_title: node.section_title,
                                        subsection_number: node.subsection_number,
                                        page_start: node.page_start,
                                        page_end: node.page_end,
                                        chunk_id: node.chunk_id
                                    } AS metadata
                                """
                                   


        # Create the Neo4j vector retriever from the existing Chunk vector index.
        self.neo4jvector = Neo4jVector.from_existing_index(
            self.embeddings,
            graph=self.graph,
            index_name="aufenthg_provision_embedding",
            node_label="Provision",
            text_node_property="text",
            embedding_node_property="legal_embedding",
            retrieval_query=self.LAW_RETRIEVAL_QUERY,
        )


        # Crea  te the retriever.
        self.retriever = self.neo4jvector.as_retriever(search_kwargs={"k": 1})


        # Prompt for scientific-paper RAG.
        self.instructions = """
        You are a german immigration law expert.

        Use only the given context to answer the user's question.
        The context comes from embedded provision chunks from a Neo4j legaldocument knowledge graph.

        When answering:
        - Prefer provisions with higher relevance to the question.
        - Mention provision titles when available.
        - Mention provision numbers when available.
        - Mention the chapter and section when available.
        - Do not mention internal Chunk IDs unless useful for debugging.
        - Do not invent provisions, law, id, chapters, or URLs.
        - If the context does not contain enough information, say that you do not know from the available context.

        Context:
        {context}
        """

        self.prompt = ChatPromptTemplate.from_messages(
            [
                ("system", self.instructions),
                ("human", "{input}"),
            ]
        )


        # Create the RAG chain.
        self.question_answer_chain = create_stuff_documents_chain(vector_llm, self.prompt)

        self.rag = create_retrieval_chain(
            self.retriever,
            self.question_answer_chain,
        )


    def get_scientific_paper_answer(self, input_text: str):
            """
            Answer a semantic question about scientific papers using Neo4j vector search.

            Example questions:
            - "What papers are relevant to quantum computing and machine learning?"
            """
            return self.rag.invoke({"input": input_text})


        # Backward-compatible alias in case another file still imports the old function name.
    def get_movie_plot(self, input_text: str):
            return self.get_scientific_paper_answer(input_text)


if __name__ == "__main__":
    v = VectorTool()
    question = "Find  documents related to the German Immigration Act (AufenthG) and" \
                " its provisions on residence permits for researchers."
    print("Question:", question)
    result = v.get_scientific_paper_answer(input_text=question)
    print("Response:", result)
      
