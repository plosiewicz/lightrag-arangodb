#!/usr/bin/env python3
"""
Multi-Hop Reasoning Demo for LightRAG + ArangoDB
Demonstrates knowledge graph traversal using New York Knicks history

This demo shows how LightRAG can answer questions that require connecting
information across multiple documents - something traditional vector search cannot do.
"""

import os
import asyncio
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

from lightrag import LightRAG, QueryParam
from lightrag.llm.openai import gpt_4o_mini_complete, openai_embed


# =============================================================================
# MULTI-HOP DOCUMENTS: New York Knicks History
# Each document contains partial information - queries require graph traversal
# =============================================================================

MULTI_HOP_DOCUMENTS = [
    # Document 1: About Madison Square Garden
    """
    Madison Square Garden, known as "The World's Most Famous Arena," is located in Midtown 
    Manhattan. It has been the home of the New York Knicks since 1968. The arena seats 
    approximately 19,812 fans for basketball games. Madison Square Garden is owned by 
    Madison Square Garden Sports Corp, which also owns the New York Rangers hockey team.
    The arena has hosted numerous historic events including concerts, boxing matches, and 
    political conventions.
    """,
    
    # Document 2: About the Knicks' Championships
    """
    The New York Knicks have won two NBA Championships in their history. Their first 
    championship came in 1970 when they defeated the Los Angeles Lakers. The second 
    championship was won in 1973, also against the Lakers. Both championship teams were 
    led by center Willis Reed, who was named Finals MVP in 1970. The 1970 championship 
    is famous for Willis Reed's iconic Game 7 appearance despite a severe leg injury.
    """,
    
    # Document 3: About Willis Reed
    """
    Willis Reed was a dominant center who played his entire 10-year NBA career with the 
    New York Knicks from 1964 to 1974. He was a 7-time All-Star and won two NBA championships.
    Reed was coached by Red Holzman during the championship years. His jersey number 19 was 
    retired by the Knicks. Reed later served as head coach of the Knicks from 1977 to 1978
    and as General Manager in the 1980s.
    """,
    
    # Document 4: About Red Holzman
    """
    Red Holzman is the most successful coach in New York Knicks history. He coached the team 
    from 1967 to 1982, compiling a record of 613 wins. Holzman led the Knicks to both of their 
    NBA championships in 1970 and 1973. His coaching philosophy emphasized team defense and 
    unselfish play, summarized in his famous phrase "see the ball." He was inducted into the 
    Basketball Hall of Fame in 1986. The Knicks retired his number 613 in his honor.
    """,
    
    # Document 5: About Patrick Ewing
    """
    Patrick Ewing was selected by the New York Knicks with the first overall pick in the 1985 
    NBA Draft. The 7-foot center played 15 seasons with the Knicks and became the franchise's 
    all-time leading scorer with 23,665 points. Ewing was an 11-time All-Star and led the 
    Knicks to the 1994 NBA Finals, where they lost to the Houston Rockets. He played his 
    college basketball at Georgetown University under coach John Thompson.
    """,
    
    # Document 6: About the 1994 NBA Finals
    """
    The 1994 NBA Finals featured the New York Knicks against the Houston Rockets. The series 
    went to seven games, with Houston winning the championship. The Rockets were led by center 
    Hakeem Olajuwon, who won Finals MVP. Game 7 is remembered for John Starks' poor shooting 
    performance, going 2-for-18 from the field. This Finals appearance was the closest the 
    Knicks came to a championship during the Patrick Ewing era. The Knicks were coached by 
    Pat Riley during this run.
    """,
    
    # Document 7: About Pat Riley
    """
    Pat Riley coached the New York Knicks from 1991 to 1995. He previously won four NBA 
    championships as head coach of the Los Angeles Lakers during the 1980s. Riley transformed 
    the Knicks into a defensive powerhouse known for their physical, grinding style of play.
    Under Riley, the Knicks reached the playoffs every season and made two Eastern Conference 
    Finals and one NBA Finals appearance. He left the Knicks in 1995 and later became president 
    of the Miami Heat.
    """
]


# =============================================================================
# MULTI-HOP QUERIES
# These questions CANNOT be answered from a single document alone
# =============================================================================

MULTI_HOP_QUERIES = [
    {
        "query": "When was the coach who led Willis Reed to championships inducted into the Hall of Fame?",
        "reasoning": "Willis Reed → Red Holzman (coach) → Hall of Fame 1986",
        "expected": "1986",
    },
    {
        "query": "Who won Finals MVP when the Knicks' all-time leading scorer lost in the NBA Finals?",
        "reasoning": "All-time leading scorer = Patrick Ewing → 1994 Finals → Hakeem Olajuwon",
        "expected": "Hakeem Olajuwon",
    },
    {
        "query": "How many championships did the coach of the 1994 Knicks win with his previous team?",
        "reasoning": "1994 Knicks coach = Pat Riley → Lakers → 4 championships",
        "expected": "Four championships",
    },
    {
        "query": "Which team did the Knicks defeat in both of their championship victories?",
        "reasoning": "1970 championship → Lakers, 1973 championship → Lakers",
        "expected": "Los Angeles Lakers",
    },
    {
        "query": "What jersey number was retired for the center who won Finals MVP in 1970?",
        "reasoning": "1970 Finals MVP = Willis Reed → Jersey #19 retired",
        "expected": "Number 19",
    },
    {
        "query": "What famous coaching phrase was used by the coach who won 613 games with the Knicks?",
        "reasoning": "613 wins = Red Holzman → 'see the ball'",
        "expected": "See the ball",
    },
]


async def run_multi_hop_demo():
    """Demonstrate multi-hop reasoning capabilities of LightRAG"""
    
    print("\n" + "=" * 80)
    print("  🏀 LightRAG Multi-Hop Reasoning Demo")
    print("  New York Knicks Knowledge Graph")
    print("=" * 80)
    print("""
    This demo shows how LightRAG answers questions that require connecting
    information across MULTIPLE documents using knowledge graph traversal.
    
    We compare two modes:
    • NAIVE:  Vector similarity only (may miss multi-hop connections)
    • HYBRID: Knowledge graph + vectors (captures relationships)
    """)
    print("=" * 80 + "\n")
    
    # Setup
    working_dir = os.getenv("LIGHTRAG_WORKING_DIR", "./working_dir")
    Path(working_dir).mkdir(exist_ok=True)
    
    print("🚀 Initializing LightRAG with ArangoDB storage...\n")
    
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
    
    # Ingest documents
    print("📄 Ingesting Knicks history documents...\n")
    for i, doc in enumerate(MULTI_HOP_DOCUMENTS, 1):
        # Show first line of each document
        first_line = doc.strip().split('\n')[0].strip()[:60]
        print(f"   [{i}/{len(MULTI_HOP_DOCUMENTS)}] {first_line}...")
        await rag.ainsert(doc.strip())
    
    print("\n✅ All documents ingested into knowledge graph\n")
    print("=" * 80)
    
    # Run multi-hop queries
    print("\n🔍 MULTI-HOP QUERY RESULTS\n")
    
    for i, q in enumerate(MULTI_HOP_QUERIES, 1):
        print(f"{'─' * 80}")
        print(f"Question {i}: {q['query']}")
        print(f"{'─' * 80}")
        print(f"📊 Reasoning Path: {q['reasoning']}")
        print(f"✓  Expected Answer: {q['expected']}\n")
        
        # Test NAIVE mode (vector-only)
        print("🔹 NAIVE Mode (vector search only):")
        try:
            naive_result = await rag.aquery(q['query'], param=QueryParam(mode="naive"))
            print(f"   {naive_result[:500]}..." if len(str(naive_result)) > 500 else f"   {naive_result}")
        except Exception as e:
            print(f"   ❌ Error: {e}")
        
        print()
        
        # Test HYBRID mode (graph + vector)
        print("🔹 HYBRID Mode (knowledge graph + vector):")
        try:
            hybrid_result = await rag.aquery(q['query'], param=QueryParam(mode="hybrid"))
            print(f"   {hybrid_result[:500]}..." if len(str(hybrid_result)) > 500 else f"   {hybrid_result}")
        except Exception as e:
            print(f"   ❌ Error: {e}")
        
        print("\n")
    
    # Summary
    print("=" * 80)
    print("  📈 DEMO COMPLETE")
    print("=" * 80)
    print("""
    Key Takeaways:
    
    1. NAIVE mode uses only vector similarity - it finds documents 
       semantically similar to the query but may miss connections.
    
    2. HYBRID mode leverages the knowledge graph to traverse 
       relationships between entities across documents.
    
    3. Multi-hop questions (requiring 2+ document connections) 
       typically perform better with HYBRID mode.
    
    Check your ArangoDB instance to explore the knowledge graph!
    """)
    print("=" * 80 + "\n")


if __name__ == "__main__":
    asyncio.run(run_multi_hop_demo())
