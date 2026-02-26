#!/usr/bin/env python3
"""
Multi-Hop Reasoning Demo for LightRAG + ArangoDB

This demo is designed to show where HYBRID mode (knowledge graph + vector)
outperforms NAIVE mode (vector search only).

Key design:
- 25+ documents to dilute naive retrieval
- "Bridge" documents that contain ONLY connecting facts
- Queries where keywords don't overlap with answer documents
- Side-by-side comparison of naive vs hybrid results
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
# CORE DOCUMENTS - The Nexova ecosystem (fabricated)
# =============================================================================

CORE_DOCUMENTS = [
    # Document 1: About PJ (no mention of car, color, or floor)
    """
    PJ Kowalski is the lead architect at Nexova Technologies in Burlington, Vermont.
    PJ graduated from Thornwood University in 2019 and specializes in distributed systems.
    They created an internal deployment tool called "Quicksilver" that improved efficiency.
    PJ's employee ID is NX-4472 and they joined the company in March 2021.
    PJ's manager is listed in the HR system as employee NX-3301.
    """,
    
    # Document 2: About Daniel (mentions floor and car but NO mention of PJ here)
    """
    Daniel Chen is the VP of Engineering at Nexova Technologies (Employee NX-3301).
    Daniel drives a vintage 1967 Mustang in cherry red - his pride and joy.
    His office is located on the 4th floor of the Nexova building in room 401.
    Daniel previously worked at Meridian Systems where he invented the Cascade Protocol.
    He has a collection of 47 antique fountain pens displayed in his office.
    """,
    
    # Document 3: About Nexova (headquarters info)
    """
    Nexova Technologies was founded in 2018 and is headquartered in Burlington, Vermont.
    The company building is nicknamed "The Nest" and has 6 floors total.
    The mascot is a silver fox named "Byte" - there's a statue in the main lobby.
    Nexova's flagship product "AetherDB" is a graph database for enterprise clients.
    The company received Series B funding from Quantum Ventures in 2023.
    """,
    
    # Document 4: About Project Starling (mentions algorithm but not inventor)
    """
    Project Starling is Nexova's secret query optimization initiative with a $2.3M budget.
    The project uses a revolutionary algorithm codenamed "Murmuration" for planning.
    Three engineers are assigned: employees NX-4472, NX-5521, and NX-5523.
    The project timeline runs from March 2024 to December 2025.
    Project status meetings are held every Tuesday at 2pm in room 401.
    """,
    
    # Document 5: About Sarah Blackwood
    """
    Sarah Blackwood is the CEO and co-founder of Nexova Technologies.
    Before founding Nexova, Sarah was a research scientist at Helios Labs in Cambridge.
    She drives a silver Tesla Model S and commutes from South Burlington daily.
    Sarah's office is on the 6th floor (the top floor) with a view of Lake Champlain.
    Her PhD thesis "Temporal Graph Analytics" inspired the creation of AetherDB.
    """,
    
    # Document 6: About the Murmuration Algorithm (inventor details)
    """
    The Murmuration Algorithm was created by employee NX-4472 during a hackathon.
    It reduces query planning time by 89% compared to traditional optimizers.
    The algorithm is named after the swirling flight patterns of starling birds.
    A $500,000 research grant was approved for further development.
    Patent application NX-2024-7891 is currently pending for this technology.
    """,
    
    # Document 7: About Wei Zhang
    """
    Wei Zhang (Employee NX-5521) is a Senior Database Engineer at Nexova.
    Wei previously spent 5 years at DataForge Inc. before joining in 2022.
    Known for the "Prism Indexer" optimization in AetherDB, Wei has 17 rubber ducks 
    on their desk as part of their debugging methodology.
    Wei's direct supervisor is employee NX-4472 according to the org chart.
    """,
    
    # Document 8: Employee Directory Bridge (CRITICAL - connects IDs to names)
    """
    NEXOVA EMPLOYEE DIRECTORY (PARTIAL):
    NX-3301: Daniel Chen, VP of Engineering, Floor 4
    NX-4472: PJ Kowalski, Lead Architect, Floor 3
    NX-5521: Wei Zhang, Senior Database Engineer, Floor 3
    NX-5522: Marcus Rivera, Co-founder, Floor 6
    NX-5523: Aisha Patel, Database Engineer, Floor 3
    """,
]

# =============================================================================
# NOISE DOCUMENTS - Unrelated fictional content to dilute retrieval
# =============================================================================

NOISE_DOCUMENTS = [
    """
    Orion Dynamics is a robotics company based in Phoenix, Arizona.
    CEO Martha Wellington founded the company in 2015 after leaving NASA.
    Their flagship product is the "Atlas Arm" - a precision robotic manipulator.
    The company has 340 employees and received Series C funding in 2022.
    Orion's headquarters is called "The Launchpad" - a converted aircraft hangar.
    """,
    """
    The Quantum Cafe is a popular coffee shop in downtown Seattle.
    Owner James Fitzgerald sources beans exclusively from Ethiopian farms.
    Their signature drink is the "Superposition Latte" with oat milk and cardamom.
    The cafe has free WiFi and hosts weekly poetry readings on Thursday nights.
    Average daily customers: 275. Most popular time: 8am-10am weekdays.
    """,
    """
    CloudNine Airways is a regional airline operating in the Pacific Northwest.
    The airline was founded by pilot Rebecca Stone in 2019.
    Fleet consists of 12 Cessna Caravans serving rural mountain communities.
    Headquarters located at Bellingham International Airport, Washington.
    The company mascot is a cartoon cloud named "Nimbus."
    """,
    """
    BioHarvest Labs conducts agricultural research in Fresno, California.
    Lead researcher Dr. Yuki Tanaka specializes in drought-resistant crops.
    The lab's greenhouse complex spans 50,000 square feet.
    Current projects include modified wheat and salt-tolerant tomatoes.
    Annual research budget: $4.2 million from USDA grants.
    """,
    """
    The Copper Kettle is an Irish pub in Boston's historic district.
    Bartender Patrick O'Brien has worked there since 1998.
    Known for their shepherd's pie and collection of 200 whiskey varieties.
    Live traditional music plays every Friday and Saturday night.
    The building dates back to 1847 and has original brick walls.
    """,
    """
    TerraForm Solutions provides landscaping services in Denver, Colorado.
    Founder Miguel Santos started the company from his garage in 2012.
    They specialize in xeriscaping and native plant installations.
    The company operates 15 trucks and employs 45 seasonal workers.
    Top client: Denver Zoo, where they maintain 23 acres of grounds.
    """,
    """
    Nordic Threads is a sustainable fashion brand from Minneapolis.
    Designer Ingrid Larsson uses only recycled and organic materials.
    Their best-selling item is the "Fjord Jacket" made from recycled plastic.
    The brand sells exclusively online and at 3 retail locations.
    2024 revenue projection: $8.5 million with 15% growth year-over-year.
    """,
    """
    Pixel Perfect Studios is a game development company in Austin, Texas.
    Creative director Sam Rodriguez previously worked at EA Games.
    Their hit game "Stellar Drift" has 2.5 million active players.
    The studio has 67 employees across development, art, and QA teams.
    Office features an arcade room with 30 vintage gaming cabinets.
    """,
    """
    Harbor View Medical Center is a hospital in San Diego, California.
    Chief of Surgery Dr. Elena Vance has 25 years of experience.
    The facility has 450 beds and handles 50,000 ER visits annually.
    Known for their cardiac care unit and robotic surgery program.
    The hospital's mascot is a pelican named "Pete" for pediatric outreach.
    """,
    """
    Alpine Adventures operates skiing and hiking tours in Aspen, Colorado.
    Owner Jake Morrison is a former Olympic ski instructor.
    They offer guided backcountry tours, avalanche training, and equipment rental.
    Peak season runs December through March with 150+ tours monthly.
    The company has a fleet of 8 snowcats for deep powder access.
    """,
    """
    Meridian Systems was a database company that operated from 1995 to 2020.
    The company was acquired by DataCorp International for $340 million.
    Their main product "MeridianDB" was popular in banking sector.
    At peak, the company employed 1,200 engineers across 5 offices.
    Headquarters was in Palo Alto, California until the acquisition.
    """,
    """
    Evergreen Publishing is a small press focused on environmental literature.
    Editor Rachel Morrison curates nature writing and climate non-fiction.
    The press releases 15-20 titles annually from their Portland office.
    Their bestseller "Silent Forests" won the 2023 Green Book Award.
    Distribution partnerships with major bookstore chains nationwide.
    """,
    """
    Velocity Fitness operates 12 gym locations across the Midwest.
    CEO Brandon Hayes started with one location in Chicago in 2016.
    Each gym features a 25-meter pool, basketball court, and climbing wall.
    Membership: 35,000 active members with $89/month standard rate.
    The company mascot is a cheetah named "Dash" - there are murals in every gym.
    """,
    """
    Spectrum Analytics provides market research services from Atlanta.
    Lead analyst Dr. David Park specializes in consumer behavior studies.
    The company uses AI-powered sentiment analysis for brand tracking.
    Major clients include Fortune 500 companies in retail and tech.
    Office located in the Peachtree Center complex on the 22nd floor.
    """,
    """
    Luna Bakery is a family-owned business in Santa Fe, New Mexico.
    Pastry chef Carmen Delgado trained at Le Cordon Bleu in Paris.
    Famous for their blue corn muffins and green chile croissants.
    The bakery opens at 5am daily and sells out by noon most days.
    They've been in the same adobe building since grandmother Rosa opened in 1952.
    """,
    """
    Cascade Brewing is a craft brewery in Bend, Oregon.
    Brewmaster Henrik Olsen sources hops from local Willamette Valley farms.
    Their signature "Cascadian Dark Ale" won gold at the Great American Beer Festival.
    The taproom seats 120 and offers tours every Saturday at 2pm.
    Annual production: 15,000 barrels with distribution across 7 western states.
    """,
    """
    Starlight Cinema is an independent movie theater in Savannah, Georgia.
    Owner Dorothy Hughes restored the 1920s art deco building in 2018.
    The single-screen theater seats 300 and shows classic films on weekends.
    Features a vintage popcorn machine and original brass fixtures.
    Monthly film noir series is popular with local university students.
    """,
    """
    Quantum Ventures is a venture capital firm based in San Francisco.
    Managing Partner Victoria Chen focuses on enterprise software investments.
    The firm has $2.3 billion in assets under management across 4 funds.
    Portfolio includes 47 companies with 8 successful IPOs since 2018.
    Notable exits: CloudScale ($450M), DataStream ($680M), SecureNet ($1.2B).
    """,
]

# =============================================================================
# HARD MULTI-HOP QUERIES - Designed to fail on naive, succeed on hybrid
# =============================================================================

HARD_QUERIES = [
    {
        "query": "What color is the car driven by the manager of employee NX-4472?",
        "reasoning": "NX-4472 = PJ (bridge doc) → PJ's manager = Daniel (doc 1) → Daniel's car = cherry red (doc 2)",
        "expected": "red",
        "why_hard": "Query mentions 'NX-4472' and 'car color' - neither appears together in any doc. Requires bridge through employee directory.",
        "hops": 3,
    },
    {
        "query": "How many rubber ducks does the person supervised by the Quicksilver creator have?",
        "reasoning": "Quicksilver creator = PJ → supervised by PJ = Wei (via NX-4472 reference) → Wei has 17 ducks",
        "expected": "17",
        "why_hard": "Query about 'rubber ducks' has no semantic overlap with 'Quicksilver'. Graph must connect PJ → Wei → ducks.",
        "hops": 3,
    },
    {
        "query": "What floor is the office of the person who approved funding for the algorithm in Project Starling?",
        "reasoning": "Project Starling algorithm = Murmuration → approved by Daniel (doc 6) → Daniel's floor = 4 (doc 2)",
        "expected": "4",
        "why_hard": "Query about 'floor' and 'funding approval' don't co-occur. Must trace Murmuration → Daniel → floor 4.",
        "hops": 3,
    },
    {
        "query": "What did the company that employed Daniel Chen before Nexova specialize in?",
        "reasoning": "Daniel before Nexova = Meridian Systems → Meridian = database company (noise doc)",
        "expected": "database",
        "why_hard": "Answer is in a NOISE document! Naive might deprioritize it. Graph connects Daniel → Meridian → database.",
        "hops": 2,
    },
    {
        "query": "What is the nickname of the building where the Prism Indexer creator works?",
        "reasoning": "Prism Indexer → Wei Zhang → Wei works at Nexova → building = The Nest",
        "expected": "The Nest",
        "why_hard": "'Prism Indexer' and 'building nickname' have zero semantic overlap. Graph connects Wei → Nexova → The Nest.",
        "hops": 3,
    },
    {
        "query": "What is the name of the statue in the lobby of the company that received funding from the VC firm with $2.3B AUM?",
        "reasoning": "VC with $2.3B AUM = Quantum Ventures → funded Nexova (doc 3) → lobby statue = Byte (mascot)",
        "expected": "Byte",
        "why_hard": "Query about 'AUM' and 'statue' have no keyword overlap with 'Byte' or 'mascot'. Must trace VC → Nexova → mascot.",
        "hops": 3,
    },
    {
        "query": "What percentage improvement does the algorithm created by the Lead Architect achieve?",
        "reasoning": "Lead Architect = PJ → PJ = NX-4472 → created Murmuration → 89% improvement",
        "expected": "89",
        "why_hard": "'Lead Architect' and 'percentage' don't co-occur. Must map title → person → algorithm → metric.",
        "hops": 3,
    },
    {
        "query": "What room number hosts the weekly meetings for the project using the algorithm named after bird flight patterns?",
        "reasoning": "Bird flight patterns = Murmuration → used in Project Starling → meetings in room 401",
        "expected": "401",
        "why_hard": "'Bird flight patterns' is a description, not a keyword. Must resolve metaphor → algorithm → project → room.",
        "hops": 3,
    },
]

# =============================================================================
# DEMO FUNCTIONS
# =============================================================================

async def run_comparison_demo():
    """Run the same queries on NAIVE vs HYBRID and compare results"""
    
    print("\n" + "=" * 80)
    print("  🔬 LightRAG Multi-Hop Reasoning: NAIVE vs HYBRID Comparison")
    print("=" * 80)
    print("""
    This demo shows where knowledge graph traversal (HYBRID mode) outperforms
    simple vector search (NAIVE mode).
    
    • 25+ documents including noise to dilute vector retrieval
    • Queries designed to require multi-hop graph traversal
    • Side-by-side comparison of both modes
    """)
    print("=" * 80 + "\n")
    
    # Clear the database for a fresh start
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
    
    # Ingest ALL documents (core + noise)
    all_docs = CORE_DOCUMENTS + NOISE_DOCUMENTS
    print(f"📄 Ingesting {len(all_docs)} documents ({len(CORE_DOCUMENTS)} core + {len(NOISE_DOCUMENTS)} noise)...\n")
    
    for i, doc in enumerate(all_docs, 1):
        first_line = doc.strip().split('\n')[0].strip()[:50]
        doc_type = "CORE" if i <= len(CORE_DOCUMENTS) else "noise"
        print(f"   [{i:2}/{len(all_docs)}] [{doc_type:5}] {first_line}...")
        await rag.ainsert(doc.strip())
    
    print(f"\n✅ Knowledge graph created with {len(all_docs)} documents!\n")
    print("=" * 80)
    
    # Run comparison queries
    print("\n🔍 NAIVE vs HYBRID COMPARISON\n")
    
    naive_correct = 0
    hybrid_correct = 0
    
    for i, q in enumerate(HARD_QUERIES, 1):
        print(f"\n{'━' * 80}")
        print(f"  QUERY {i}: {q['query']}")
        print(f"{'━' * 80}")
        print(f"  📊 Why this is hard: {q['why_hard']}")
        print(f"  🔗 Reasoning path: {q['reasoning']}")
        print(f"  ✓  Expected answer: {q['expected']}")
        print(f"{'─' * 80}")
        
        expected_lower = q['expected'].lower()
        
        # Test NAIVE mode
        print(f"\n  🔵 NAIVE MODE (vector search only):")
        try:
            naive_result = await rag.aquery(q['query'], param=QueryParam(mode="naive"))
            naive_str = str(naive_result)
            naive_has_answer = expected_lower in naive_str.lower()
            
            if naive_has_answer:
                print(f"     ✅ Found expected answer")
                naive_correct += 1
            else:
                print(f"     ❌ Missing expected answer '{q['expected']}'")
            
            # Show truncated response
            print(f"     Response: {naive_str[:300]}{'...' if len(naive_str) > 300 else ''}")
            
        except Exception as e:
            print(f"     ❌ Error: {e}")
        
        # Test HYBRID mode
        print(f"\n  🟢 HYBRID MODE (knowledge graph + vector):")
        try:
            hybrid_result = await rag.aquery(q['query'], param=QueryParam(mode="hybrid", enable_rerank=False))
            hybrid_str = str(hybrid_result)
            hybrid_has_answer = expected_lower in hybrid_str.lower()
            
            if hybrid_has_answer:
                print(f"     ✅ Found expected answer")
                hybrid_correct += 1
            else:
                print(f"     ❌ Missing expected answer '{q['expected']}'")
            
            # Show truncated response
            print(f"     Response: {hybrid_str[:300]}{'...' if len(hybrid_str) > 300 else ''}")
            
        except Exception as e:
            print(f"     ❌ Error: {e}")
    
    # Summary
    print("\n" + "=" * 80)
    print("  📊 FINAL COMPARISON")
    print("=" * 80)
    print(f"""
    NAIVE MODE:  {naive_correct}/{len(HARD_QUERIES)} correct ({100*naive_correct//len(HARD_QUERIES)}%)
    HYBRID MODE: {hybrid_correct}/{len(HARD_QUERIES)} correct ({100*hybrid_correct//len(HARD_QUERIES)}%)
    
    {'🎉 HYBRID outperformed NAIVE!' if hybrid_correct > naive_correct else ''}
    {'🤔 Results were similar - queries may need to be harder' if hybrid_correct == naive_correct else ''}
    {'😕 NAIVE did better - this is unexpected' if hybrid_correct < naive_correct else ''}
    
    The difference demonstrates the value of knowledge graph traversal
    for complex multi-hop queries where:
    
    • Query terms don't appear in answer documents
    • Information is spread across multiple documents  
    • Entity relationships must be followed (not just keyword matching)
    
    Explore the knowledge graph: http://localhost:8530
    Database: multihop | Username: root | Password: openSesame
    """)
    print("=" * 80 + "\n")


if __name__ == "__main__":
    asyncio.run(run_comparison_demo())
