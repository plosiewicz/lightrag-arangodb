#!/usr/bin/env python3
"""
Multi-Hop Reasoning Demo for LightRAG + ArangoDB
Uses COMPLETELY FABRICATED data to prove RAG retrieval is working

All names, projects, and facts are fictional - the LLM cannot know these
from its training data. Correct answers prove the knowledge graph is working.
"""

import os
import asyncio
import logging
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Use the 'multihop' database for this demo
os.environ["ARANGO_DATABASE"] = "multihop"

from lightrag import LightRAG, QueryParam
from lightrag.llm.openai import gpt_4o_mini_complete, openai_embed


# =============================================================================
# Suppress LightRAG's vector similarity bug errors (upstream issue)
# =============================================================================
class VectorSimilarityFilter(logging.Filter):
    def filter(self, record):
        if "VECTOR_SIMILARITY" in record.getMessage():
            return False
        return True

logging.getLogger().addFilter(VectorSimilarityFilter())
logging.getLogger("lightrag").addFilter(VectorSimilarityFilter())


# =============================================================================
# FABRICATED DOCUMENTS - The LLM has ZERO prior knowledge of these facts
# =============================================================================

FABRICATED_DOCUMENTS = [
    # Document 1: About PJ
    """
    PJ Kowalski is the lead architect at Nexova Technologies, a startup based in 
    Burlington, Vermont. PJ specializes in distributed systems and graduated from 
    the fictional Thornwood University in 2019 with a degree in Computer Science.
    PJ's favorite programming language is Rust, and they are known for creating 
    the internal tool called "Quicksilver" which reduced deployment times by 73%.
    PJ reports directly to Daniel Chen, the VP of Engineering.
    """,
    
    # Document 2: About Daniel
    """
    Daniel Chen serves as the VP of Engineering at Nexova Technologies. Before 
    joining Nexova, Daniel worked at a company called Meridian Systems for 8 years.
    Daniel holds 3 patents in database optimization and is the inventor of the 
    "Cascade Protocol" - a fictional data synchronization method. Daniel's office 
    is on the 4th floor of the Nexova headquarters, known internally as "The Nest."
    Daniel hired PJ Kowalski in 2021 after seeing their work on open-source projects.
    """,
    
    # Document 3: About Nexova Technologies
    """
    Nexova Technologies was founded in 2018 by Sarah Blackwood and Marcus Rivera.
    The company's headquarters, called "The Nest," is a 6-story building in Burlington.
    Nexova's flagship product is called "AetherDB" - a fictional graph database that 
    competes with traditional solutions. The company mascot is a silver fox named 
    "Byte." Nexova received $47 million in Series B funding from Quantum Ventures 
    in 2023. The company has exactly 127 employees as of 2024.
    """,
    
    # Document 4: About Project Starling
    """
    Project Starling is Nexova's secret initiative to build a next-generation 
    query optimizer. The project is led by PJ Kowalski and has a budget of $2.3 
    million. Project Starling uses a revolutionary algorithm called "Murmuration" 
    that PJ invented during a weekend hackathon. The project started on March 15, 
    2024 and is expected to complete by December 2025. Three engineers work on 
    Starling: PJ Kowalski, Wei Zhang, and Aisha Patel.
    """,
    
    # Document 5: About Sarah Blackwood (Co-founder)
    """
    Sarah Blackwood co-founded Nexova Technologies with Marcus Rivera in 2018.
    Sarah previously worked as a research scientist at the fictional Helios Labs.
    She holds a PhD in Computer Science from MIT (fabricated degree focus: 
    "Temporal Graph Analytics"). Sarah's original thesis inspired the creation 
    of AetherDB. She currently serves as CEO and her office is on the 6th floor 
    of The Nest. Sarah is known for her Monday morning "Coffee & Code" sessions.
    """,
    
    # Document 6: About the Murmuration Algorithm
    """
    The Murmuration Algorithm was invented by PJ Kowalski during the 2024 Spring 
    Hackathon at Nexova. It's named after the swirling patterns of starling birds.
    The algorithm reduces query planning time by 89% compared to traditional methods.
    Daniel Chen personally approved $500,000 in additional funding after seeing 
    the initial demo. The algorithm is the core innovation behind Project Starling 
    and is patent-pending under application number NX-2024-7891.
    """,
    
    # Document 7: About Wei Zhang
    """
    Wei Zhang joined Nexova Technologies in 2022 as a Senior Database Engineer.
    Wei works on Project Starling alongside PJ Kowalski and Aisha Patel. Before 
    Nexova, Wei spent 5 years at a company called DataForge Inc. Wei's specialty 
    is index optimization, and they created the "Prism Indexer" used in AetherDB.
    Wei's desk is decorated with 17 rubber ducks, a tradition from their debugging 
    methodology. Wei reports to Daniel Chen through PJ Kowalski.
    """,
]


# =============================================================================
# MULTI-HOP QUERIES - Answers require connecting multiple documents
# =============================================================================

FABRICATED_QUERIES = [
    {
        "query": "Who invented the algorithm used in the project led by Daniel Chen's direct report?",
        "reasoning": "Daniel's report = PJ → PJ leads Project Starling → uses Murmuration → invented by PJ",
        "expected": "PJ Kowalski",
        "hops": 3,
    },
    {
        "query": "How much additional funding did the VP of Engineering approve for the algorithm invented at the Spring Hackathon?",
        "reasoning": "VP = Daniel Chen → Murmuration Algorithm (hackathon) → $500,000 approved by Daniel",
        "expected": "$500,000",
        "hops": 2,
    },
    {
        "query": "What is the name of the building where the co-founder who previously worked at Helios Labs has her office?",
        "reasoning": "Helios Labs → Sarah Blackwood → office in The Nest",
        "expected": "The Nest",
        "hops": 2,
    },
    {
        "query": "What company did the creator of the Prism Indexer work at before joining Nexova?",
        "reasoning": "Prism Indexer → Wei Zhang → previously at DataForge Inc.",
        "expected": "DataForge Inc.",
        "hops": 2,
    },
    {
        "query": "What is the patent application number for the algorithm that reduces query planning time by 89%?",
        "reasoning": "89% reduction → Murmuration Algorithm → patent NX-2024-7891",
        "expected": "NX-2024-7891",
        "hops": 2,
    },
    {
        "query": "How many rubber ducks are on the desk of the engineer who reports to the person who created Quicksilver?",
        "reasoning": "Quicksilver → PJ Kowalski → Wei reports to PJ → 17 rubber ducks",
        "expected": "17",
        "hops": 3,
    },
    {
        "query": "What is the name of the company mascot at the startup founded by the inventor of AetherDB's core thesis?",
        "reasoning": "AetherDB thesis → Sarah Blackwood → co-founded Nexova → mascot is Byte",
        "expected": "Byte (a silver fox)",
        "hops": 3,
    },
    {
        "query": "What floor is the office of the person who hired the lead of Project Starling?",
        "reasoning": "Project Starling lead = PJ → hired by Daniel Chen → office on 4th floor",
        "expected": "4th floor",
        "hops": 3,
    },
]


async def run_fabricated_demo():
    """Demonstrate multi-hop reasoning with fabricated data"""
    
    print("\n" + "=" * 80)
    print("  🔬 LightRAG Multi-Hop Reasoning Demo")
    print("  FABRICATED DATA - Proving RAG Retrieval Works")
    print("=" * 80)
    print("""
    All entities in this demo are COMPLETELY FICTIONAL:
    • PJ Kowalski, Daniel Chen, Sarah Blackwood - made up people
    • Nexova Technologies, AetherDB, Project Starling - made up companies/products
    • Murmuration Algorithm, Quicksilver, Prism Indexer - made up technologies
    
    The LLM has ZERO prior knowledge of these facts.
    Correct answers PROVE the knowledge graph retrieval is working!
    """)
    print("=" * 80 + "\n")
    
    # Clear the database for a fresh start (ensures repeatable demo)
    from arango import ArangoClient
    db_name = "multihop"
    arango_host = os.environ.get("ARANGO_HOST", "http://arangodb:8529")
    arango_password = os.environ.get("ARANGO_PASSWORD", "openSesame")
    
    print(f"🗄️  Preparing fresh '{db_name}' database...")
    client = ArangoClient(hosts=arango_host)
    sys_db = client.db("_system", username="root", password=arango_password)
    
    if sys_db.has_database(db_name):
        sys_db.delete_database(db_name)
        print(f"   🗑️  Cleared existing database")
    sys_db.create_database(db_name)
    print(f"   ✅ Created fresh '{db_name}' database\n")
    
    # Setup
    working_dir = os.getenv("LIGHTRAG_WORKING_DIR", "./working_dir")
    Path(working_dir).mkdir(exist_ok=True)
    
    print("🚀 Initializing LightRAG with ArangoDB...\n")
    
    rag = LightRAG(
        working_dir=working_dir,
        llm_model_func=gpt_4o_mini_complete,
        embedding_func=openai_embed,
        graph_storage="ArangoDBStorage",
        kv_storage="ArangoDBKVStorage",
        vector_storage="ArangoDBVectorStorage",
        doc_status_storage="ArangoDBDocStatusStorage",
    )
    await rag.initialize_storages()
    print("✅ LightRAG initialized\n")
    
    # Ingest fabricated documents
    print("📄 Ingesting FABRICATED documents...\n")
    for i, doc in enumerate(FABRICATED_DOCUMENTS, 1):
        first_line = doc.strip().split('\n')[0].strip()[:60]
        print(f"   [{i}/{len(FABRICATED_DOCUMENTS)}] {first_line}...")
        await rag.ainsert(doc.strip())
    
    print("\n✅ Fabricated knowledge graph created!\n")
    print("=" * 80)
    
    # Run multi-hop queries
    print("\n🔍 MULTI-HOP QUERY RESULTS\n")
    print("If answers are correct, RAG retrieval is PROVEN to work!\n")
    
    correct_count = 0
    
    for i, q in enumerate(FABRICATED_QUERIES, 1):
        print(f"{'─' * 80}")
        print(f"Question {i} ({q['hops']}-hop): {q['query']}")
        print(f"{'─' * 80}")
        print(f"📊 Reasoning Path: {q['reasoning']}")
        print(f"✓  Expected: {q['expected']}\n")
        
        # Test HYBRID mode (knowledge graph + vector)
        print("🔗 HYBRID Mode Response:")
        try:
            result = await rag.aquery(q['query'], param=QueryParam(mode="hybrid"))
            result_str = str(result)
            
            # Check if expected answer is in response
            expected_lower = q['expected'].lower()
            result_lower = result_str.lower()
            
            # Handle variations in expected answers
            is_correct = any(exp in result_lower for exp in [
                expected_lower,
                expected_lower.replace("$", ""),
                expected_lower.replace(",", ""),
            ])
            
            if is_correct:
                print(f"   ✅ CORRECT! Found expected answer.")
                correct_count += 1
            else:
                print(f"   ⚠️  Check if '{q['expected']}' appears in response")
            
            # Print truncated response
            print(f"\n   Response: {result_str[:600]}{'...' if len(result_str) > 600 else ''}")
            
        except Exception as e:
            print(f"   ❌ Error: {e}")
        
        print("\n")
    
    # Summary
    print("=" * 80)
    print(f"  📈 RESULTS: {correct_count}/{len(FABRICATED_QUERIES)} queries answered correctly")
    print("=" * 80)
    print(f"""
    {'🎉 EXCELLENT!' if correct_count >= 6 else '⚠️  Some queries may need review'}
    
    Since all data was FABRICATED, correct answers prove:
    
    1. ✅ Documents were successfully ingested into ArangoDB
    2. ✅ Knowledge graph was built with entities and relationships  
    3. ✅ Multi-hop traversal is working (connecting PJ → Daniel → Nexova, etc.)
    4. ✅ The LLM is using retrieved context, NOT its training data
    
    Explore the knowledge graph in ArangoDB: http://localhost:8530
    Database: multihop | Username: root | Password: openSesame
    """)
    print("=" * 80 + "\n")


if __name__ == "__main__":
    asyncio.run(run_fabricated_demo())
