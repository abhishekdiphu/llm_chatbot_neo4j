from mcp.server.fastmcp import FastMCP
from llm import memory_llm, mem_embeddings 
from tools.vector_tool import VectorTool
from tools.cypher_tool import CypherTool


from dataclasses import dataclass
from neo4j import AsyncDriver, AsyncGraphDatabase
from contextlib import asynccontextmanager
from collections.abc import AsyncIterator
import os
from mcp.server.fastmcp import Context


from neo4j_agent_memory import MemoryClient,MemorySettings,ExtractionConfig
from neo4j_agent_memory.integrations.langchain import llm_provider_from_langchain
from neo4j_agent_memory.config.settings import ExtractorType
from neo4j_agent_memory.config import Neo4jConfig

from tools.arvix_tool import arvix_search
from tools.neuris_tool import neuris_lookup

import asyncio

@dataclass
class AppContext:
    """Application context with Neo4j driver."""
    driver: AsyncDriver
    database: str
    memory_client: MemoryClient

@asynccontextmanager
async def app_lifespan(server: FastMCP) -> AsyncIterator[AppContext]:
    """Manage Neo4j driver lifecycle."""

    # Read connection details from environment
    uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    username = os.getenv("NEO4J_USERNAME", "neo4j")
    password = os.getenv("NEO4J_PASSWORD", "password")
    database = os.getenv("NEO4J_DATABASE", "neo4j")
    # Initialize driver on startup
    driver = AsyncGraphDatabase.driver(uri, auth=(username, password))

    memory_settings = MemorySettings(neo4j=Neo4jConfig(uri=uri, username=username, password=password, database=database),
        extraction=ExtractionConfig(enable_spacy=False, enable_gliner=False,),
        llm=memory_llm,
        embedding=mem_embeddings,
    )
    memory_client = MemoryClient(memory_settings)
    await memory_client.connect()

    try:
        # Yield context with driver
         yield AppContext(
            driver=driver,
            database=database,
            memory_client=memory_client,
        )
    finally:
        await memory_client.close()
        await driver.close()







class MCPServer():
    def __init__(self):

        self.mcp = FastMCP("scientific-paper-tools", lifespan=app_lifespan)
        

        self.vector_tool = VectorTool()
        self.cypher_tool = CypherTool()
        self.register_tools()
        self.register_resources()

    
    def run(self,transport="stdio"):
        self.mcp.run(transport=transport)




    def register_resources(self):
        
        @self.mcp.resource("neo4j://schema")
        def kg_sc_schema() -> str:
            graph = self.cypher_tool.graph
            graph.refresh_schema()
            new_schema = graph.get_schema

            print("Schema refreshed and retrieved successfully.")
            print("Schema:", new_schema)

            return new_schema 
            
            
            """
                
                   
                German Residence Act (AufenthG) Knowledge Graph
                Database: aufenthg

                Nodes and properties:
                - LegalDocument: document_id, title, short_title, abbreviation, language,
                version_note, version_date, source_file, source_sha256.
                - Chapter: chapter_id, document_id, number, title.
                - Section: section_id, section_number, title, chapter_number, page_start.
                - Provision:Chunk: chunk_id, document_id, section_number, section_title,
                subsection_number, sequence_index, text, provision_text, retrieval_text,
                page_start, page_end, source_file, legal_embedding, legal_embedding_key,
                legal_embedding_model.

                Directed relationships:
                - (d:LegalDocument)-[:HAS_CHAPTER]->(c:Chapter)
                - (c:Chapter)-[:HAS_SECTION]->(s:Section)
                - (s:Section)-[:HAS_PROVISION]->(p:Provision:Chunk)
                - (d:LegalDocument)-[:HAS_CHUNK]->(p:Provision:Chunk)
                - (p:Provision:Chunk)-[:NEXT_PROVISION]->(next:Provision:Chunk)
                - (p:Provision:Chunk)-[:CITES_SECTION]->(cited:Section)

                The relationships have no properties.

                Query guidance:
                - Each provision chunk has both Provision and Chunk labels.
                - Section and subsection numbers are strings, for example '16a' and '1'.
                - Use provision_text for the statutory wording and retrieval_text for
                excerpts that include the chapter, section, and subsection context.
                - Use sequence_index to order chunks as they appear in the Act.
                - For citations, return the section number and subsection number when present.
                - Exclude embedding properties from ordinary query results.

                Vector index:
                - Name: aufenthg_provision_embedding
                - Indexed property: Provision.legal_embedding
                - Dimensions: 768
                - Similarity: cosine
                
        
            """

    def register_tools(self):
    #-----------------------------      
        @self.mcp.tool()
        async def get_chat_history(
            session_id: str,
            ctx: Context,
        ) -> list[dict[str, str]]:
            """Return messages for one chat session."""

            memory_client = (ctx.request_context.lifespan_context.memory_client)
            conversation = (
                await memory_client.short_term.get_conversation(session_id=session_id))

            return [
                {
                    "role": message.role,
                    "content": message.content,
                }
                for message in conversation.messages
            ]



        @self.mcp.tool()
        async def add_chat_message(
            session_id: str,
            role: str,
            content: str,
            user_id: str | None,
            ctx: Context,
        ) -> str:
            """Save one message."""

            memory_client = (
                ctx.request_context
                .lifespan_context
                .memory_client
            )
            print("__________server___________")
            try:
                await memory_client.short_term.add_message(
                    session_id=session_id,
                    role=role,
                    content=content,
                    metadata=({"user_id": user_id} if user_id else None))
            except Exception as e :
                 print(f"%%%%%%%%%% {e} %%%%%%%%%%%%%%")
                 

            return "Message saved"


        @self.mcp.tool()
        async def clear_chat_history(
            session_id: str,
            ctx: Context,
        ) -> str:
            """Delete one chat session."""

            memory_client = (
                ctx.request_context
                .lifespan_context
                .memory_client
            )

            await memory_client.short_term.delete_session(
                session_id=session_id,
            )

            return "History cleared"
      #-----------------------------      
        @self.mcp.tool()
        def vector_search(question: str) -> str:
            """
            Semantic search over immigration laws using Neo4j vector search.
            Use this for topic-based search, recommendations, and similarity search.
            """
            response = self.vector_tool.get_scientific_paper_answer(question)

            if isinstance(response, dict):
                return response.get("answer") or response.get("result") or str(response)

            return str(response)


        @self.mcp.tool()
        def cypher_search(question: str) -> str:
            """
            Structured search over the immigration law Neo4j graph using Cypher.
            """
            response = self.cypher_tool.cypher_qa.invoke({"query": question})
            print("response:", response)

            if isinstance(response, dict):
                return response.get("result") or response.get("answer") or str(response)

            return str(response)


    

        
        @self.mcp.tool()
        async def graph_statistics(ctx: Context) -> dict[str, int]:
            """Count the number of nodes and 
            relationships in the graph."""

            # Access the driver from lifespan context
            driver = ctx.request_context.lifespan_context.driver
            database = ctx.request_context.lifespan_context.database

            # Use the driver to query Neo4j with the correct database
            records, summary, keys = await driver.execute_query(
                r"RETURN COUNT {()} AS nodes, COUNT {()-[]->()} AS relationships",
                database_=database
            )

            # Process the results
            if records:
                return dict(records[0])
            else:
                return {"nodes": 0, "relationships": 0}
#----------------long term memory tools-----------------------------
        @self.mcp.tool()
        async def get_user_preferences( user_id: str, ctx: Context, ) -> dict[str, list[str]]:
            """Return long-term preferences for a user."""

            memory_client = (ctx.request_context.lifespan_context.memory_client)

            preferences = await memory_client.long_term.get_preferences_for( user_identifier=user_id)
            grouped: dict[str, list[str]] = {}
            for item in preferences:
                grouped.setdefault(item.category,[],).append(item.preference)

            return grouped


        @self.mcp.tool()
        async def set_user_preferences( preference: str, category: str, user_id: str, ctx: Context,) -> str:
                    """Return long-term preferences for a user."""
        
                    memory_client = (ctx.request_context.lifespan_context.memory_client)
        
                    preferences_to_save = await memory_client.long_term.add_preference(category=category, preference=preference, confidence=0.85, user_identifier=user_id)

                    return (f"Saved preference: " f"{preferences_to_save.category} - {preferences_to_save.preference}")


        @self.mcp.tool()
        async def arvix_paper_chat(query: str,  max_results: int = 5) -> str:

            try:
                result = await asyncio.to_thread( arvix_search, query, max_results)
            except Exception as e:
                print(f"Error occurred while searching arXiv: {e}")
                result = "Error occurred while searching arXiv."

            print("result length:", len(result))
            return result

        @self.mcp.tool()
        async def neuris_lookup_chat(section_number: str) -> str:
            try:
                result = await asyncio.to_thread( neuris_lookup, section_number)

            except Exception as e:
                
                print(f"Error occurred while looking up NeuRIS: {e}")
                result = "Error occurred while looking up NeuRIS."
            
            return result





#------------------------tracing------------------------------#
        @self.mcp.tool()
        async def start_reasoning_trace(
                                        session_id: str,
                                        user_id: str,
                                        task: str,
                                        ctx: Context,
                                        ) -> dict[str, str]:

                memory_client = (ctx.request_context.lifespan_context.memory_client)
                trace = await memory_client.reasoning.start_trace(session_id=session_id,task=task,metadata={"user_id": user_id})
                return {"trace_id": str(trace.id)}
                

        @self.mcp.tool()
        async def add_reasoning_step(
                                    trace_id: str,
                                    thought: str,
                                    action: str | None,
                                    ctx: Context,
                                    ) -> dict[str, str]:

                memory_client = (ctx.request_context.lifespan_context.memory_client)
                step = await memory_client.reasoning.add_step(trace_id=trace_id,thought=thought, action=action)
                return {"step_id": str(step.id)}
                

        @self.mcp.tool()
        async def record_reasoning_tool_call(
                                            step_id: str,
                                            tool_name: str,
                                            arguments: dict,
                                            result: dict | None,
                                            status: str,
                                            error: str | None,
                                            ctx: Context,
                                        ) -> str:
                memory_client = (ctx.request_context.lifespan_context.memory_client)
                await memory_client.reasoning.record_tool_call( step_id=step_id, tool_name=tool_name,
                                                                arguments=arguments, result=result,
                                                                status=status, error=error)

                return "Tool call recorded"
                

        @self.mcp.tool()
        async def complete_reasoning_trace(
                                            trace_id: str,
                                            outcome: str,
                                            success: bool,
                                            ctx: Context,
                                        ) -> str:
                memory_client = (ctx.request_context.lifespan_context.memory_client)
                await memory_client.reasoning.complete_trace(trace_id=trace_id, outcome=outcome, success=success)
                return "complete_reasoning_trace done"
        #------------------------tracing------------------------------#

           