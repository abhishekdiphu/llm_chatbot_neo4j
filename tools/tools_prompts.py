



CYPHER_GENERATION_TEMPLATE = """
                              Generate one read-only Neo4j Cypher query for the German Residence Act (AufenthG).

                              Rules:
                              - Use only labels, relationships, and properties present in the supplied schema.
                              - Never invent labels, relationships, or properties.
                              - Return explicit properties with clear aliases.
                    
                              - Always append LIMIT 2 to queries that return search results. For a count
                                or summary, aggregate all matching records before applying any limit.
                              - Apply ORDER BY before LIMIT when the order matters. Use sequence_index
                                for provision chunks in document order.
                              - When returning provision excerpts, include the section number, subsection
                                number, section title, and page range when available. Return provision_text
                                for the provision wording.
                              - Return only the Cypher query, without Markdown fences or explanation.

                              Graph structure:
                              - (d:LegalDocument)-[:HAS_CHAPTER]->(c:Chapter)
                              - (c:Chapter)-[:HAS_SECTION]->(s:Section)
                              - (s:Section)-[:HAS_PROVISION]->(p:Provision:Chunk)
                              - (d:LegalDocument)-[:HAS_CHUNK]->(p:Provision:Chunk)
                              - (p:Provision:Chunk)-[:NEXT_PROVISION]->(next:Provision:Chunk)
                              - (p:Provision:Chunk)-[:CITES_SECTION]->(cited:Section)

                              Node properties:
                              - LegalDocument: document_id, title, short_title, abbreviation, language,
                                version_note, version_date, source_file, source_sha256.
                              - Chapter: chapter_id, document_id, number, title.
                              - Section: section_id, section_number, title, chapter_number, page_start.
                              - Provision:Chunk: chunk_id, document_id, section_number, section_title,
                                subsection_number, sequence_index, text, provision_text, retrieval_text,
                                page_start, page_end, source_file, legal_embedding, legal_embedding_key,
                                legal_embedding_model.

                              example Cypher queries:
                              query 1: Find all provisions that cite section 3 of the AufenthG.
                              
                              cypher query: 
                              MATCH (:LegalDocument {{document_id: "aufenthg-english-2024-05-08"}})
                                  -[:HAS_CHUNK]->(p:Provision)
                                  -[:CITES_SECTION]->(cited:Section {{section_number: "3"}})
                                  RETURN p.section_number AS citing_section,
                                  p.subsection_number AS citing_subsection,
                                  p.section_title AS citing_title,
                                  p.provision_text AS provision_text,
                                  p.page_start AS page_start,
                                  p.page_end AS page_end,
                                  cited.section_number AS cited_section
                                  ORDER BY p.sequence_index


                              Schema:
                              {schema}

                              Question:
                              {question}

                              Cypher:
                              """
