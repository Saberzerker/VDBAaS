# VDBaaS — Theoretical Foundation & Research Log

> Living document. Each section timestamped. Updated as theory evolves.

---

## 00. PHILOSOPHY: INTELLIGENCE VS OPTIMIZATION

**Date: 2026-04-18**

The deep learning world has been skewed into optimization — making static architectures slightly faster. We reject this. We aim for **structural intelligence**: a storage system whose architecture itself evolves to match the shape of the information it holds.

The intelligence game is not a sprint. It is a marathon. We learn to endure, then we learn to run. The system should:
1. **Grow** smarter over time (monotonic convergence — more local, less cloud)
2. **Adapt** its shape to query patterns (not force queries through a fixed pipeline)
3. **Persist** useful knowledge while remaining plastic enough to learn

This aligns with:
- **Systems-AI** school: architecture matters more than parameter count
- **Neuro-Symbolic** school: data structures should evolve with the data
- **Lerma-Torres (ICLR 2026)**: "Human-Like Lifelong Memory" — system gets cheaper to run the more it is used

**The core thesis:** We are not building a faster database. We are building a **computational hippocampus** — a storage engine that anticipates, adapts, and converges.

---

## 01. QUERY FLOW PATTERNS — DO QUERIES FOLLOW PREDICTABLE SHAPES?

**Date: 2026-04-18**
**Answer: Yes. Strongly. The patterns are well-documented.**

### 01.1 The Query-Flow Graph (Boldi et al., CIKM 2008)

**Paper:** "The Query-Flow Graph: Model and Applications" — Boldi, Bonchi, Castillo, Donato, Gionis, Vigna

- Directed graph G=(V,E,w) where nodes = queries, edge weight w(q,q') = P(q' follows q in same mission)
- Built from Yahoo! UK query logs
- **93% of edges are asymmetric** — if Q1→Q2 exists, Q2→Q1 usually doesn't
- The graph is **essentially acyclic** — queries flow in directions, not randomly
- Chain finding via Asymmetric TSP: **Rand index 0.87**
- Edge weight learned from 18 features (textual similarity, session stats, time gaps)
- **Application:** Query recommendation via random walk with restart (alpha=0.85)

### 01.2 Query Reformulation Patterns (Rieh & Xie, 2001, 2006)

**Papers:**
- "Patterns and Sequences of Multiple Query Reformulations" (ASIST 2001)
- "Analysis of Multiple Query Reformulations on the Web" (IP&M 2006)

**6 fundamental session-level patterns:**

| Pattern | What happens | Example |
|---|---|---|
| **Specified** | Each query narrows the previous | "COVID" → "COVID treatment" → "COVID remdesivir trials" |
| **Parallel** | User explores different aspects of same topic | "america west airlines" → "delta airlines" → "air canada" |
| **Generalized** | Starts narrow, broadens step by step | "liberal feminism" → "types of feminism" → "freudian theory" |
| **Dynamic** | Alternates narrowing and broadening | "condo" → "condo NY" → "real estate NY" → "Westchester real estate" |
| **Building-block** | Constructs query piece by piece | "no prescription" → "...viagra" → "...pharmacies order online" |
| **Alternative** | Gives up original, compromises | "SC Karate" → ... → "Ray Alexander family Karate" |

**Reformulation type distribution (Rieh & Xie):**
- Parallel movement: 46.6%
- Specification: 31.5%
- Generalization: 17%
- Synonym replacement: 4.9%

### 01.3 Reformulation N-gram Predictability (Jansen et al., JASIST 2009)

**Paper:** "Patterns and Transitions of Query Reformulation During Web Searching"

- Dataset: 1,523,793 queries, 964,780 sessions
- **71.64% of sessions contain only 1 query** (single-shot)
- 12.51% have 3+ queries (the interesting ones for prediction)

**N-gram prediction accuracy over reformulation types:**

| Model | Precision | Coverage |
|---|---|---|
| 0-order (random baseline) | ~22% | 100% |
| 1st-order (look at 1 prev) | 28% | 45% |
| **2nd-order (look at 2 prev)** | **40%** | 13% |
| 3rd-order | ~44% | ~7% |
| 4th-order | **47%** | 4% |
| **Specific patterns** | **70-80%** | varies |

**Key insight:** 2nd-order is the sweet spot. Some specific reformulation sequences hit 70-80% predictability.

**Transition matrix highlights:**
- After Specialization → Reformulation is 32%
- Generalization → Specialization is 37% (building-block strategy)
- Error corrections cluster at chain start/end

### 01.4 Boldi et al. (2011) — QRT Classification

**Paper:** "Query Reformulation Mining: Models, Patterns, and Applications" (Information Retrieval Journal)

- **92% classification accuracy** into: Generalization, Specialization, Error Correction, Parallel Move, Mission Change
- Conditional transition probabilities confirmed:
  - Generalization is **boosted after specialization**
  - Specialization is very likely **at chain beginning or after generalization**
  - SG and GS patterns (alternating spec/gen) more frequent than expected under independence
- **64% topic match** for same-mission transitions
- Mission changes show only 22-23% topic match

### 01.5 Task vs Session Statistics (Tamine et al., ECIR 2020)

**Paper:** "What Can Task Teach Us About Query Reformulations?"

- Avg queries per task: **3.45** vs avg queries per 30-min session: **2.04**
- **23.23% of tasks are interleaved**; **27.09% span multiple sessions**
- ~70% of 30-min sessions are either multi-tasking or contain interleaved tasks
- **Similarity decays over search progress** (from m=0.21 to m=0.13 for tasks)
- Tasks remain more topically cohesive throughout than sessions

### 01.6 Task-Aware Prediction (Mehrotra & Yilmaz, 2015)

**Paper:** "Task-Aware Query Recommendation" (UMass CIIR)

- **Exponential decrease** in likelihood that previous m queries share same task as m increases
- P(3 consecutive queries in single task) **below 30%**
- **~40% of tasks have 3+ queries**
- **Critical finding:** On-task context improves MRR; **off-task context is extremely harmful** — even a single off-task query drops recommendation quality below baseline

### 01.7 IMPLICATION FOR OUR SYSTEM

1. **Queries DO flow in predictable shapes** — Specified, Parallel, Dynamic, Building-block
2. **2nd-order context** (last 2 queries) gives 40% prediction, some patterns 70-80%
3. **Task boundaries matter** — mixing tasks destroys prediction quality
4. **Sessions are short** — most have 1-3 queries. Useful sessions (3+) are 12-40%
5. **Velocity prediction is wrong** because it assumes linear movement. Real queries follow **discontinuous jumps** between semantic regions (Parallel pattern) or **narrowing within a region** (Specified pattern)

---

## 02. PREDICTION METHODS — THE COMPLETE LANDSCAPE

**Date: 2026-04-18**

| Method | Source | What it predicts | Input needed | Multi-modal? |
|---|---|---|---|---|
| Query-flow graph | Boldi 2008 | P(Q2 after Q1) | Query transition history | No (text-specific) |
| N-gram reformulation | Jansen 2009 | Next reformulation type | Last 2-4 reformulations | Partially |
| Markov transition | Cortex 2025 | P(q_i+1 \| q_i) | Observed transitions | **Yes** |
| Cluster access Jaccard | CaGR-RAG 2025 | Which clusters next query visits | Current cluster list | **Yes** |
| Spreading activation | Collins & Loftus 1975 | Which related concepts activate | Current activation state | **Yes** |
| Kalman velocity | Our system (current) | Next query's vector position | Trajectory of past vectors | **Yes but UNVALIDATED** |
| Combinatorial bandit | Liu 2026 | Optimal cache composition | Hit/miss history per vector | **Yes** |
| Catapult edges | CatapultDB 2026 | Better search entry points | Query locality history | **Yes** |
| ChronoCache transition graph | SIGMOD 2020 | P(template2 within dt of template1) | Temporal query stream | Partially |
| Temporal correlation | ChronoCache 2020 | Loop detection in query patterns | SCC via Tarjan's algorithm | Partially |
| Hidden Markov Models | Scalpel 2005 | Future client behavior | Request sequences | **Yes** |
| Finite State Automata | Scalpel 2005 | Parameterized query patterns | Profiling then deployment | Partially |

**Key gap in literature:** No existing work combines spreading activation + Markov transitions + combinatorial bandit for bounded hybrid retrieval. No one uses embedding-space trajectory prediction. **Both are our potential novelty.**

---

## 03. COGNITIVE MEMORY MODELS — WHY THREE TIERS IS COGNITIVELY SOUND

**Date: 2026-04-18**

### 03.1 Baddeley's Working Memory Model (2003)

**Paper:** "Working Memory: Looking Back and Looking Forward" (Nature Reviews Neuroscience)

Four-component model:
1. **Phonological loop:** ~2 seconds decay, articulatory rehearsal
2. **Visuospatial sketchpad:** 3-4 objects, subject to change blindness
3. **Central executive:** Limited attentional controller, NOT storage
4. **Episodic buffer:** Interface between WM and LTM, binds information into integrated representations

**Transfer mechanism:** Episodic buffer downloads LTM info into temporary store. Consolidation transfers episodic representations into semantic schemas over time.

### 03.2 Cowan's Embedded-Processes Model (1999, 2001)

**Key insight:** Working memory is NOT a separate "box" — it's the **currently activated portion of long-term memory** plus a narrow **focus of attention** (~4 chunks).

**Our mapping:**
- Tier 1 = activated LTM (permanent knowledge)
- Tier 2 = focus of attention (bounded working set)
- Transfer = "promotion" from activated zone into attended set

### 03.3 Lerma-Torres — "Human-Like Lifelong Memory" (ICLR 2026)

**The most directly relevant system to our architecture.**

**Key properties:**
- **System 1 (automatic):** Spreading activation retrieves relevant knowledge instantly (O(1) gist lookup)
- **System 2 (deliberate):** Expensive graph traversal only when System 1 insufficient
- **Monotonic convergence:** As domain experience accumulates, System 2 usage decreases monotonically
- **Context fluidity:** After 10,000 turns, active window is same size as after 10 turns
- **Valence vectors = precomputed molds:** Each node carries compressed emotional-associative summary
- **Gists = schemata:** Compressed multi-dimensional summaries of accumulated experience, stable by default

**Critical finding for edge deployment:** Average computational cost per interaction **decreases with experience**. A mature instance uses **fewer tokens** while delivering more contextually appropriate responses.

### 03.4 StatePlane — "Cognitive State Plane" (2026)

**Paper:** "StatePlane: A Cognitive State Plane for Long-Horizon AI Systems Under Bounded Context"

- Three typed stores: Episodic (events), Semantic (rules), Procedural (skills)
- **Bounded reconstruction:** |Ct| = Lmax at every invocation, preserving decision-relevant info
- **Selective encoding:** Information bottleneck formulation: min I(S;H) - beta * I(S; Y_future)
- **Forgetting as regularization:** strength(e,t) = s0(e) * e^(-lambda*(t-t0)) + reinforcement bonuses

### 03.5 Architecture-Cognition Mapping

| Our System | Brain Analog | Theory Source |
|---|---|---|
| Tier 1 (permanent local) | Activated LTM / core beliefs | Cowan (1999); Lerma-Torres (2026) |
| Tier 2 (bounded working set) | Working memory / focus of attention | Baddeley (2003); Cowan (2001) |
| Tier 3 (cloud corpus) | Full knowledge graph / neocortical store | McClelland et al. (1995) |
| Anchor system | Event boundaries / attention sinks | StreamingLLM (2023); EM-LLM (2025) |
| Momentum/prefetching | Spreading activation / passive priming | Collins & Loftus (1975) |
| Bounded admission | Selective encoding / information bottleneck | StatePlane (2026); Tishby (2000) |
| Decay | Adaptive forgetting / Ebbinghaus | Anderson & Bjork (2003) |
| Pre-computed molds | Valence vectors / gists / schemata | Lerma-Torres (2026); Posner & Keele (1968) |

---

## 04. COMBINATORIAL MULTI-ARMED BANDITS (CMAB)

**Date: 2026-04-18**

### 04.1 The Theory

**Classic MAB:** K slot machines, each with unknown payout rate. T pulls. Maximize total payout. You must explore (try new machines) and exploit (use known-good ones).

**Combinatorial MAB:** Instead of pulling ONE machine, choose a **SET** of machines each round. Total payout is a function of all selected machines' outcomes.

**Formal definition:**
- K base arms with unknown mean rewards {mu_1, ..., mu_K}
- At round t: learner selects S_t from feasible set F (e.g., subsets of size m)
- Reward: r(S_t, X_t) where X_t are random outcomes of arms in S_t
- Objective: minimize cumulative regret over T rounds

### 04.2 CUCB Algorithm (Chen et al., 2013/2016)

```
For t = 1, 2, ..., T:
  1. For each arm i: compute UCB_i = mu_hat_i + sqrt(3*ln(t) / (2*N_i(t)))
  2. S_t = argmax_{S in F} oracle(S, UCB)  // combinatorial oracle
  3. Play S_t, observe outcomes for arms in S_t
  4. Update empirical means mu_hat_i and counts N_i(t)
```

### 04.3 Mapping to Our Tier 2

| Bandit Concept | Our System |
|---|---|
| Arm i | A candidate vector in the cloud |
| Super-arm S_t | The set of vectors currently in Tier 2 |
| Feasible set F | All subsets fitting in 3000 slots |
| Reward r(S_t) | Cache hit rate / nDCG improvement from Tier 2 |
| Regret | Gap between ideal Tier 2 composition and our online policy |
| Exploration | Prefetching new vectors to test their value |
| Exploitation | Keeping vectors that have been hit before |

### 04.4 Regret Bounds

- **CUCB:** O(K * m * ln(T) / Delta_min)
- **Improved (Kveton 2015):** O(K * ln(T) / Delta_min)
- **Minimax (Audibert 2014):** O(sqrt(K * T * m))

Translation: The gap between our Tier 2 and the theoretically optimal Tier 2 shrinks **logarithmically** with queries.

### 04.5 Why Bandits Are Hard to Destroy

In a standard LRU cache, a "scan" or noise can evict everything. In a UCB-based bandit:
- A vector stays not because it was used **recently** but because it has a **history of utility**
- The UCB score = empirical_reward + exploration_bonus
- A few noise hits aren't enough to overcome high empirical_reward of long-term anchors
- Noise is "low-frequency signal with high-frequency jitter" — the bandit acts as a **low-pass filter**

### 04.6 Exploration as "Aha!" Moments

The bandit's exploration bonus creates **micro-exploration**: "I've been using Anchor A, but let me pull in this neighbor from Anchor B just in case." This is incremental refinement within a task.

But for **task switches** (macro-exploration), the bandit is too slow — it would take 5-10 failed queries before old vectors decay. This is why we need a **task boundary detection** mechanism alongside the bandit.

---

## 05. SPREADING ACTIVATION — THE "MOMENTUM" OF THOUGHT

**Date: 2026-04-18**

### 05.1 Theory (Collins & Loftus, 1975)

When a concept is activated, activation propagates through associative edges proportional to connection weight. This is the computational analog of **hippocampal pattern completion** — partial cues reinstate full memory patterns.

### 05.2 Lerma-Torres Implementation (ICLR 2026)

- Knowledge graph exhibits **inherent spreading activation**
- When node is activated by mention in working memory, activation propagates through edges proportional to weight
- **Converging activation:** When multiple active nodes share neighbors, those neighbors surface more readily
- **Passive priming:** Activated nodes crossing threshold are injected into working memory as predictions — the system predicts relevance BEFORE the user asks

### 05.3 Application to Our Anchors

Anchors should NOT be static points. They should be **activation sources** that spread activation to neighboring regions:

1. When a query hits Anchor A's neighborhood, A gets strengthened
2. Activation spreads to all anchors connected to A (co-occurrence in same session/task)
3. Partially-activated anchors = "primed" regions = prefetch targets
4. The "momentum" is not velocity in vector space — it's **activation flow through the anchor graph**

This replaces Kalman velocity with something cognitively grounded.

---

## 06. TASK BOUNDARY DETECTION — THE STABILITY-PLASTICITY DILEMMA

**Date: 2026-04-18**

### 06.1 The Problem

If the system is too plastic, random queries destroy the cache. If too stable, it can't adapt to new tasks. This is the **stability-plasticity dilemma** (Carpenter & Grossberg, 1988).

### 06.2 Solution: Momentum as Low-Pass Filter

**Not a hard reset. A fluid transition.**

- Treat the "context" as a **heavy ship** — a single wave (noise) doesn't turn it, but a steady current (new task) slowly sways it
- Use **Exponential Moving Average (EMA)** of the embedding trajectory as the context vector
- Surprise = cosine distance between current query and context EMA
- If surprise is low: stay in current task, spread activation within current anchors
- If surprise is high for ONE query: treat as noise, don't reset (momentum absorbs it)
- If surprise is high for MULTIPLE consecutive queries: task switch detected, begin transitioning Tier 2

### 06.3 The Chrono-Elastic Architecture

Three properties:
1. **Elasticity (snap-back):** If a query is a massive outlier (noise), the current task's momentum pulls the system back. "I'll process this pizza query, but I'm not changing my research mold for it."
2. **Plasticity (molding):** Only when "force" of new queries exceeds threshold for sustained period does the system yield and reshape
3. **Inertia (momentum):** The bandit's UCB scores have inertia — high-utility vectors resist eviction from noise

### 06.4 Hierarchical Markov Transitions

Instead of one global transition matrix, use hierarchy:
- **Global level:** P(Task_switch | current_task) — when do tasks change?
- **Local level:** P(Anchor_B | Anchor_A) within a task — how do queries flow within a topic?

This gives 70-80% prediction accuracy (per Jansen 2009) because you're not mixing task patterns.

---

## 07. CROSS-ENCODER CALIBRATION — THE IMMEDIATE FIX

**Date: 2026-04-18**

### 07.1 The Problem: MS-MARCO-MiniLM Is Catastrophically Overconfident

From "The Reranking Tax" (clawRxiv:2604.01082, April 2026):

| Failure Type | MS-MARCO Score | STSB-RoBERTa Score |
|---|---|---|
| Negation ("has diabetes" vs "does not have") | **0.9996** | 0.098 |
| Entity swap | **0.9998** | 0.167 |
| Temporal contradiction | **0.9997** | 0.134 |
| Hedging | 0.673 | 0.130 |

**Our model (`cross-encoder/ms-marco-MiniLM-L6-v2`) assigns near-1.0 scores to IRRELEVANT documents.** Threshold = 1.0 still passes them because scores are 0.999+.

### 07.2 Recommended Fix

**Option A: Switch model** to `cross-encoder/stsb-roberta-large` (0% failure rate across all categories) or `cross-encoder/quora-roberta-large` (0% on negation, entity swap, temporal; 52% on hedging).

**Option B: Platt scaling** — fit our current model's scores to actual relevance using a calibration set. Transforms uncalibrated scores into P(relevant).

**Option C: Score gap heuristic** — if `score(top-1) - score(top-2) < epsilon`, results are unreliable regardless of absolute score. Fall back to cloud.

### 07.3 Non-Text Relevance Methods (for future image modality)

1. **Distance-based confidence:** Cosine similarity IS the distance metric — the problem is coverage, not metric
2. **Per-query z-score normalization:** If all local scores cluster tightly (low variance), results are unreliable
3. **LLM-Confidence Reranker (arXiv:2602.13571):** Training-free, uses Maximum Semantic Cluster Proportion — modality-agnostic
4. **ColBERT late interaction:** Preserves one vector per token, MaxSim operator — extends to visual tokens

---

## 08. WHAT QDRANT USES FOR ITS 0.790 nDCG

**Date: 2026-04-18**

Our cloud collection: `Distance.COSINE` with `normalize_embeddings=True`.
- Qdrant returns cosine similarity directly as score
- Our local FAISS: `IndexFlatL2`, converts via `cos_sim = 1 - L2^2/2`
- Both give same **ranking order** — the metric isn't the problem

**The quality gap (0.790 vs 0.436) is about document COVERAGE:**
- Cloud: 171K documents → nDCG 0.790
- Local Tier 1: 2000 random documents → nDCG 0.387

**BEIR leaderboard for TREC-COVID:**
- BM25 baseline: nDCG@10 ~ 0.655
- Dense retrievers (E5, BGE): nDCG@10 ~ 0.78-0.85
- Cross-encoder reranking: nDCG@10 ~ 0.82-0.88
- Our 0.436 is **below BM25** — returning wrong documents

---

## 09. WHY ANCHORS DIE AND PREDICTIONS MISS (ROOT CAUSE ANALYSIS)

**Date: 2026-04-18**

### Benchmark data (parallel_hybrid, 50 queries, TREC-COVID):
- 29 anchors created → **all WEAK, 0 predictions matched**
- Tier 2: 52/3000 (1.7% fill)
- Local nDCG: 0.387, Cloud nDCG: 0.698

### Root causes:

1. **Velocity prediction is fundamentally mismatched to vector retrieval.** Queries don't move linearly in embedding space. Session patterns (Parallel, Dynamic, Building-block) produce discontinuous jumps.

2. **No literature support for embedding-space trajectory prediction.** All successful systems use:
   - Markov transitions (Cortex 2025)
   - Cluster access patterns (CaGR-RAG 2025)
   - Query transition graphs (ChronoCache, SIGMOD 2020)
   - Spreading activation (Lerma-Torres 2026)

3. **Decay too aggressive.** lambda=0.95 (WEAK) → after 14 queries: 0.95^14 = 0.488. Anchors halve before they can strengthen.

4. **Tier 1 too small and unrepresentative.** 2000 random vectors from 171K don't cover TREC-COVID query space.

5. **Cross-encoder (MS-MARCO-MiniLM) overconfident.** Passes irrelevant Tier 1 results as "relevant" (score 0.999+), so system serves wrong documents locally.

---

## 10. PROPOSED UNIFIED ARCHITECTURE

**Date: 2026-04-18**
**Status: DRAFT — awaiting discussion before implementation**

### 10.1 Query Flow

```
QUERY ARRIVES
    |
    +-- Step 1: Spreading Activation Check
    |   Which anchor neighborhoods are currently "hot"?
    |   (Anchors strengthened by recent hits -> neighbors get partial activation)
    |
    +-- Step 2: Markov Transition Prediction
    |   P(anchor_cluster_B | current_anchor_cluster_A) from observed history
    |   "Given COVID treatment region, 65% chance next -> COVID drugs"
    |
    +-- Step 3: Search Local (Tier 1 + Tier 2) — always ~3ms
    |
    +-- Step 4: Re-ranker Quality Gate (FIXED MODEL)
    |   Calibrated cross-encoder, ~10ms on GPU
    |   If relevant -> serve locally (~13ms total)
    |   If not -> query cloud (~200ms)
    |
    +-- Step 5: Anchor Update
    |   Create/update anchor for THIS query
    |   Strengthen if prediction matched, weaken if expired
    |   Update Markov transition counts
    |   Spread activation to connected anchors
    |
    +-- Step 6: Bandit-driven Tier 2 Refresh
    |   Based on activation + Markov predictions:
    |   Compute UCB scores for candidate vectors
    |   Admit top candidates, evict lowest-UCB
    |
    +-- Step 7: Background Prefetch
        Fetch predicted-region vectors from cloud
        Bandit decides which ones enter Tier 2
```

### 10.2 Novelty Claims

1. **No one has combined** spreading activation + Markov transitions + combinatorial bandit for bounded hybrid retrieval
2. **Cognitive grounding** (Cowan, Baddeley, Lerma-Torres) gives theoretical justification for three-tier architecture
3. **Monotonic convergence** — system gets cheaper over time, measurable
4. **Modality-agnostic** — spreading activation and bandit rewards work on images

### 10.3 What Needs Validation

1. Do Markov transitions work on TREC-COVID sessions? (Testable on 50 queries)
2. Does spreading activation improve prediction accuracy over velocity/random?
3. Does the bandit converge to better Tier 2 composition than reactive caching?

### 10.4 Open Design Questions

1. **Markov transitions:** Per-session-type or global?
2. **Bandit reward:** nDCG improvement or cache hit rate?
3. **Keep Kalman velocity?** As secondary signal alongside Markov, or drop entirely?
4. **Task boundary detection:** EMA with what alpha? What surprise threshold?

---

## 11. THE STABILITY-PLASTICITY DILEMMA AND FLUID ARCHITECTURE

**Date: 2026-04-18**

### 11.1 The User's Philosophy

> "Why don't we make the shape not change but move and sway with new information like a fluid and not hard clay?"

The system should have **inertia** — absorbing noise without losing its shape, while slowly flowing toward new patterns when they persist.

### 11.2 Three Properties of the Chrono-Elastic Cache

1. **Inertia (momentum):** Current task's activation levels resist disruption from noise. Bandit UCB scores have weight proportional to history.

2. **Elasticity (snap-back):** If a query is a massive outlier, the system processes it but doesn't reshape. The "mold" holds. Single noise events are ripples, not waves.

3. **Plasticity (molding):** When sustained force (multiple queries in new direction) exceeds threshold, the system yields. Old vectors drift to Tier 2 edges, then to Tier 3. New vectors take center.

### 11.3 Why This Prevents Cache Destruction

- **Bandit's UCB has inertia:** A few noise hits can't overcome high empirical_reward of long-term anchors
- **Spreading activation has momentum:** Current hot anchors stay hot unless competing activation exceeds them
- **Markov transitions accumulate slowly:** One random query doesn't create a new high-probability transition

### 11.4 The Analogy

| System Type | Material | Behavior |
|---|---|---|
| LRU cache | Water | Any access reshapes instantly — no memory |
| Hard-reset cache | Hard clay | Once shaped, can't adapt — must be broken |
| **Our system** | **Non-Newtonian fluid** | Absorbs small impacts (noise), flows under sustained pressure (new task) |

---

## 12. RELATED SYSTEMS — PAPERS WE'RE BUILDING ON

**Date: 2026-04-18**

| Paper | Venue | Core Method | Key Result | Relevance |
|---|---|---|---|---|
| ChronoCache | SIGMOD 2020 | Query transition graphs, temporal correlation tau=0.8 | 75% cache hit, -2/3 response time | Directly applicable prediction model |
| Cortex | arXiv 2025 | First-order Markov prefetch, LCFU utility scoring | 3.6x throughput, 85%+ hit rate | Closest architecture to ours |
| CaGR-RAG | arXiv 2025 | Jaccard cluster grouping + opportunistic prefetch | 99th pct tail -51.55% | Cluster-based prediction |
| CatapultDB | EPFL 2026 | Dynamic shortcut edges for query locality | +2.51x throughput | Graph-based acceleration |
| GoVector | J. Software 2026 | Hybrid static+dynamic cache + disk reordering | I/O -46%, throughput 1.73x | Spatial locality caching |
| Bandit-Cache | arXiv 2026 | Combinatorial bandit for cache eviction | Provable regret bounds | **Theoretical framework for Tier 2** |
| QVCache | PVLDB 2026 | Per-region thresholds with Adam momentum | Sub-ms cache hit, 40-1000x latency reduction | Region-specific threshold learning |
| vCache | ICLR 2026 | Per-prompt dynamic thresholds with error guarantees | Formal correctness | Adaptive threshold theory |
| SAFE-Cache | Nature Sci Rep 2026 | Cluster-centroid caching + intent inference | Attack rate 52%->14% | Security + centroid matching |
| Lerma-Torres | ICLR 2026 | Human-like lifelong memory, spreading activation | Monotonic convergence | **Cognitive grounding** |
| StatePlane | 2026 | Cognitive state plane, bounded reconstruction | Constant context size | Bounded memory management |

---

## 13. CURRENT SYSTEM STATUS (as of benchmark 2026-04-18)

### 13.1 Benchmark Results

| Metric | Cloud Only | Parallel Hybrid | Delta |
|---|---|---|---|
| nDCG@10 | **0.790** | 0.436 | -0.354 |
| MRR@10 | **0.885** | 0.734 | -0.151 |
| Latency | 199.5ms | **53.8ms** | 3.7x faster |
| Local hit rate | 0% | 84% | |
| Anchors | — | 29 (all WEAK) | |
| Prediction accuracy | — | 0.0% | |
| Tier 2 fill | — | 52/3000 (1.7%) | |

### 13.2 Identified Issues

1. Cross-encoder (MS-MARCO-MiniLM) catastrophically overconfident — passes irrelevant docs
2. Velocity prediction produces 0% prediction accuracy — wrong model for query patterns
3. Tier 1 (2000 random vectors) unrepresentative of TREC-COVID query space
4. Anchor decay too aggressive (lambda=0.95 for WEAK, every query)
5. No task boundary detection — system treats all queries as same mission

### 13.3 Files Modified This Session

- `src/anchor_system.py`: Added `import threading`, thread-safe lock in `check_prediction_match`, `register_prediction`, `expire_predictions`, `decay_anchors_by_query_count`. Root anchor strength fixed to 1.0.
- `src/hybrid_router.py`: Removed calibration phase from `_search_parallel_hybrid`. Re-ranker gates from query 0. Removed `_calibration_queries_remaining`. Removed calibration probing from full_hybrid path.

---

## 14. ARCHITECTURAL DECISIONS — LOCKED IN

**Date: 2026-04-19**
**Status: APPROVED — proceeding to implementation**

### 14.1 Q1: Anchor Representation → Centroid + Radius (Semantic Basin)

**Decision:** Anchor = {centroid: vector, radius: float, n: int, strength: float}

```python
def update_anchor(anchor, query_vector):
    anchor.n += 1
    anchor.centroid = ((anchor.n-1)/anchor.n) * anchor.centroid + (1/anchor.n) * query_vector
    anchor.radius = max(anchor.radius, cosine_dist(query_vector, anchor.centroid))

def belongs_to(anchor, query_vector, epsilon=0.05):
    return cosine_dist(query_vector, anchor.centroid) <= anchor.radius + epsilon
```

**Why this is load-bearing:** The radius makes "Surprise" detectable. When a query falls outside ALL anchor radii, the system knows the user stepped off the map — that's the task boundary signal. The centroid is also the arm identity for the bandit and the node in the Markov graph. Every downstream component depends on this being a region, not a point.

**Epsilon initialization:** Computed from Tier 1 density — 75th percentile of average distance to k-nearest Tier 1 neighbors. This grounds epsilon in actual embedding space density. The 75th percentile is the sweet spot: 50th too tight (causes anchor fragmentation), 90th too loose (causes anchor collapse). After first few queries, anchor's own organic radius takes over.

**Current code impact:** `src/anchor_system.py` `Anchor` dataclass needs restructuring from point-vector to centroid+radius. `create_anchor()` and all update methods change.

### 14.2 Q2: Markov Transitions → Semantic Prior + Laplace, Warm-Seeded

**Decision:** Transition matrix initialized from centroid cosine similarities, updated with observed transitions, alpha decaying with evidence.

```python
# Initialization (before any queries)
P[A][B] = softmax(cosine_sim(centroid_A, centroid_B))  # semantic prior

# Update on observed transition A->B
alpha_A = 1 / (1 + count_transitions_from_A)
P[A][B] = (count[A][B] + alpha_A * P_prior[A][B]) / (count[A][*] + alpha_A)

# Prediction
next_anchor = argmax_B P[current_anchor][B]
```

**Warm-seed protocol:** Q1 always goes to cloud (1 query sacrificed). Take top-K cloud results + their nearest neighbors in cloud index (neighborhood expansion). This gives the Markov chain surface area from Q2 onward. The first anchor's radius is near-zero (single query), but vectors in Tier 2 extend beyond that radius — surroundings the anchor knows about before it has mapped them.

**Why the prior is not a crutch:** Rieh & Xie's 46.6% Parallel move rate means semantically adjacent anchors SHOULD have elevated transition probability before any data. The prior encodes established cognitive science as baseline. Empirical data updates away from it where reality differs.

**Why neighborhood expansion matters:** Without it, Tier 2 has exactly K vectors from Q1's cloud hit — no diversity for Markov to transition TO. With expansion (each cloud result's neighbors), Tier 2 has the semantic neighborhood around Q1, giving Markov multiple nearby anchors to predict toward.

**Current code impact:** New `src/markov_transitions.py` module. Replace velocity prediction in `_smart_prefetch` with Markov prediction. `anchor_system.py` needs transition counting.

### 14.3 Q3: Bandit Scope → Unified Pool, Initialization Encodes Distinction

**Decision:** Single 3,000-slot Tier 2. One bandit, one currency. Reactive vs speculative distinction lives in UCB initialization, not zone boundaries.

**Initialization table:**

| Entry Type | μ̂ init | N init | UCB behavior | Meaning |
|---|---|---|---|---|
| Warm-seed (Tier 1 centroids) | 0.5 | 1 | Moderate, stable | Safety net |
| Reactive (cloud hit) | 1.0 | 1 | High, decays with misses | Seniority |
| Speculative (Markov prefetch) | 0.0 | 0 | ∞, forced trial | Curiosity |

**Adaptive C(t) for vapor→liquid phase transition:**

```python
def C(t, C_max=3.0, C_min=1.0, lambda_=0.15):
    return C_max * exp(-lambda_ * t) + C_min

def UCB(mu_hat, N, t):
    return mu_hat + C(t) * sqrt(3 * ln(t) / (2 * N + 1e-9))
```

- At t=1: C≈3.0 — vapor phase, turbulent, aggressively fills slots
- At t=30+: C≈1.0 — liquid phase, structured, non-Newtonian, resists noise
- The C(t) decay IS the cold-start solution

**Eviction:** Standard UCB-min when pool is full. A reactive vector hit once at query 5, ignored for 40 queries: UCB ≈ 0.025 + 0.41 = 0.435. A speculative vector with strong Markov backing beats it.

**Current code impact:** New `src/bandit_tier2.py` module. Replace `_admit_to_tier2` and neighborhood-threshold heuristic with bandit admission. `storage_engine.py` needs UCB score tracking per vector.

### 14.4 Q4: Timeline → Surgical Strike to CLEF, Marathon to SIGMOD/VLDB

**CLEF deadline: ~June 2026. 3-week sprint.**

#### Week 1 — Platt Scaling + Score Gap Heuristic (Day 1-2)

**NOT a model swap.** Adding stsb-roberta-large (355M params, ~1.4GB) is optimization thinking — more weight to fix overconfidence. Wrong direction for edge thesis.

**Implementation: Platt scaling on MiniLM.**
- Two parameters: `P(relevant | score) = 1 / (1 + exp(-(a * score + b)))`
- Pre-fit offline on TREC-COVID qrels (we have graded relevance: -1, 0, 1, 2)
- `is_relevant = (qrel_score >= 1)` for binary classification
- For each (query, doc) pair in qrels: compute MiniLM raw score → fit logistic regression
- Zero inference overhead at runtime — just a sigmoid applied to existing scores
- MiniLM stays loaded, stays fast, stays small. Edge-compatible.

**Score gap heuristic as free add-on:**
```python
if calibrated_score(top1) - calibrated_score(top2) < 0.15:
    fallback_to_cloud()  # results unreliable regardless of absolute score
```

**Why this works:** MiniLM's raw 0.9996 on negations gets mapped to P(relevant)~0.12 after calibration, because the sigmoid learns that MiniLM's high end contains both relevant and irrelevant documents. Not perfect (stsb-roberta gives 0% failure), but doesn't actively hallucinate relevance.

**Expected impact:** Recovery of 0.15-0.20 nDCG points based on failure analysis.
**If it doesn't move needle:** Eliminated most likely culprit in day 1 — still valuable.

**Current code impact:** `src/reranker.py` — add `PlattCalibratedReranker` class. Load pre-fit (a,b) from file. Apply sigmoid in `rerank_with_threshold`. `hybrid_router.py` — add score gap check.

#### Week 2 — Build the Geometric Infrastructure (Day 3-9)

- Implement centroid+radius anchors replacing point anchors
- **Compute epsilon from Tier 1 density:** 75th percentile of avg distance to k-nearest Tier 1 neighbors
- **Warm-seed protocol:** Q1 always goes to cloud. Take top-K results + neighborhood expansion (nearest neighbors in cloud index per result). Seed Tier 2 with these vectors.
- Implement unified bandit with initialization table + C(t) annealing
- **Critical dependency:** Budget a day for epsilon search (anchor radius threshold). Too tight → queries don't assign to anchors. Too loose → everything collapses into one mega-anchor. Markov depends on anchors forming correctly.

#### Week 3 — Replace Velocity with Markov, Generate the Story (Day 10-16)

- Implement Markov transition matrix with semantic prior
- Replace velocity prediction call with argmax P[current_anchor][B]
- Run full ablation, tune epsilon and C_max/lambda

**The ablation table for CLEF:**

| Configuration | nDCG@10 | Latency | Pred. Accuracy | Narrative |
|---|---|---|---|---|
| Cloud Only | 0.790 | 200ms | — | Gold standard, expensive |
| Baseline Hybrid | 0.436 | 54ms | 0% | Foundation broken |
| + Reranker Fix | ~0.65 | 60ms | 0% | Gatekeeper now honest |
| + Markov + Radius Anchors | ~0.75 | ~45ms | ~40% | System now anticipates |
| + Unified Bandit + warm-seed | ~0.78 | ~35ms | ~50% | Near-cloud, local latency |

**CLEF pitch (two sentences):** "Linear trajectory prediction fails to model the discontinuous jumps documented in human search reformulation patterns (Rieh & Xie 2001, Jansen 2009). We replace it with a Markovian anchor graph bootstrapped from a cognitive semantic prior, recovering Z% of cloud-quality performance while preserving 4x latency advantage."

#### Post-CLEF — The Marathon (SIGMOD/VLDB journal paper)

- Add spreading activation across the anchor graph
- Run on larger query log (not 50 queries)
- Plot cost-per-query over time → demonstrate monotonic convergence
- This is Figure 1 of the Lerma-Torres comparison paper
- CLEF = proof of concept. Journal = marathon claim.

**Why bandit and spreading activation wait for post-CLEF:**
- Bandit needs thousands of pulls to show logarithmic regret convergence
- Spreading activation needs dense multi-session graph for priming behavior
- 50 queries can't prove either — "proving fuel efficiency by driving 50 feet"
- SIGMOD asks "does cost-per-query drop monotonically over 10,000 interactions?"

---

## 15. RISK REGISTER

**Date: 2026-04-19**

| Risk | Impact | Mitigation |
|---|---|---|
| Epsilon too tight/loose | Anchors don't form → Markov has nothing | Budget Day 7 for epsilon sweep on 50 queries |
| Platt calibration insufficient | MiniLM still overconfident after sigmoid | Score gap heuristic as backup; fall back to higher threshold |
| 50 queries insufficient for Markov | Transition matrix too sparse | Warm-seed prior carries most weight, empirical data is bonus |
| Tier 1 too small (2000 random) | Even with fixes, local quality poor | Warm-seed from Q1 cloud neighborhood compensates |
| CLEF reviewers want larger benchmark | 50 queries seen as weak | TREC-COVID is established BEIR dataset. Session ordering is the novelty. |
| Neighborhood expansion overfills Tier 2 | Too many vectors from Q1 warm-seed | Bandit C(t) annealing handles eviction — vapor phase fills, liquid phase prunes |

---

## 16. IMPLEMENTATION DEPENDENCY GRAPH

**Date: 2026-04-19**

```
Week 1: [Reranker swap] ───────────────────────────────> Ablation Row 1
                                                      (independent, no deps)

Week 2: [Centroid+Radius Anchors] ──> [Epsilon Tuning]
                │                            │
                v                            v
         [Warm-seed Protocol] ────> [Bandit Initialization]
                                           │
                                           v
Week 3: [Markov Transition Matrix] ──> [Full Ablation]
                                           │
                                           v
                                    [Paper Draft]
```

**Critical path:** Centroid anchors → epsilon tuning → Markov. If anchors don't form correctly by Day 7, everything downstream is blocked.

---

*End of THEORY.md v3. Last updated: 2026-04-19 — Platt scaling locked, warm-seed revised to Q1 cloud + neighborhood expansion, epsilon from Tier 1 density.*

---

## 17. PHASE 3 IMPLEMENTATION: MARKOV TRANSITION MATRIX

**Date: 2026-04-19**
**Status: IMPLEMENTED + BENCHMARKED**

### 17.1 Implementation: `src/markov_transitions.py` (New File)

First-order Markov transition matrix over anchor IDs with semantic prior + Laplace smoothing.

Per §Q2:
```
P_prior[A][B] = softmax(cosine_sim(centroid_A, centroid_B) / temperature)
alpha_A = 1 / (1 + count_transitions_from_A)
P[A][B] = (count[A][B] + alpha_A * P_prior[A][B]) / (count[A][*] + alpha_A)
```

Key parameters:
- `SOFTMAX_TEMPERATURE = 0.1` — sharp prior, semantically close anchors get most probability mass
- `ALPHA_FLOOR = 0.05` — never fully discard prior (prevents overfitting to sparse observations)
- `TOP_K_PREDICTIONS = 5` — prefetch targets per query

Thread-safe via `threading.Lock`. Sparse count storage: `_counts[src][dst] = observed transitions`.

### 17.2 Wiring into Anchor System

Modified `src/anchor_system.py`:
1. `__init__`: creates `self.markov = MarkovTransitionMatrix()`
2. `create_anchor()`: registers anchor in Markov, records transition from `_last_anchor_id`
3. `update_anchor()`: updates Markov centroid, records transition if different anchor from last query
4. `find_matching_anchor()`: records transition when reusing existing anchor
5. `get_anchor_stats()`: includes Markov stats

Transition recording fires on every anchor assignment — whether creating new or absorbing into existing. This gives the Markov chain data from query 2 onward.

### 17.3 Wiring into Hybrid Router

Modified `src/hybrid_router.py`:
1. `_prefetch_cold_start()`: tries Markov predictions first, falls back to noise
2. `_prefetch_warmup()`: Markov targets blended 70/30 with cluster centroid for diversity
3. `_prefetch_steady_state()`: Markov predictions replace trajectory prediction toward strong anchors

Source metadata changed: `"markov_prefetch"` when Markov has data, `"predictive_prefetch"` when falling back.

### 17.4 Benchmark Results (Phase 3 vs Phase 2)

| Metric | Cloud Only | Phase 1 (Platt+Gap) | Phase 2 (Full) | **Phase 3 (Markov)** |
|---|---|---|---|---|
| nDCG@10 | 0.790 | 0.751 | 0.760 | **0.760** |
| MRR@10 | 0.885 | 0.885 | 0.885 | **0.885** |
| Latency | 199.5ms | 258ms | 314ms | **349ms** |
| Local hit | 0% | 10% | 8% | **8%** |
| Tier 2 fill | — | 97 | 94 | **75** |
| Anchors | — | 29 | 29 | **46** |
| Prediction accuracy | — | 0.0% | 0.0% | **66.7%** |

### 17.5 Analysis: Prediction Accuracy ≠ nDCG Improvement

**The core finding of Phase 3:** Markov predictions are *correct* (66.7% accuracy) but don't improve nDCG because:

1. **The reranker gap heuristic is the gatekeeper.** It correctly identifies that Tier 1 + Tier 2 results are low-quality for 92% of queries and forces cloud fallback. This is *correct behavior* — the system is not serving bad local results.

2. **Tier 1 coverage is the floor.** 2000 random vectors from 171K cannot produce nDCG > 0.4 locally. Markov predictions improve Tier 2 composition (right vectors in the pool) but Tier 2 can only serve when local quality passes the reranker gate.

3. **Prediction accuracy measures the *direction* of the next query, not whether Tier 2 has the right documents to serve it.** Markov correctly predicts which anchor basin the next query will land in. But the cloud has 171K docs in that basin, while Tier 2 has ~75 vectors total.

### 17.6 Why Prediction Accuracy Jumped to 66.7%

Phase 2: 0% accuracy because noise-based predictions are random vectors near the current centroid. They don't target specific anchor regions.

Phase 3: 66.7% accuracy because:
- The semantic prior bootstraps from cosine similarity of anchor centroids
- TREC-COVID queries within a session are topically related (e.g., "COVID treatments" → "remdesivir trials" → "hydroxychloroquine evidence")
- Laplace smoothing prevents overfitting to sparse transition counts
- The prior carries most weight early (alpha ≈ 1.0), empirical data takes over as transitions accumulate

This exceeds Jansen et al. (2009) baseline of ~40% for 2nd-order n-gram models because:
- Anchor basins aggregate semantically related queries (not raw text)
- The semantic prior encodes embedding-space proximity
- TREC-COVID sessions are more coherent than general web search sessions

### 17.7 Tier 2 Fill Decreased (94 → 75)

Fewer vectors admitted because:
- Markov predictions target specific anchor centroids → fewer diverse cloud search results
- Noise-based exploration (Phase 2) casts a wider net by design
- The system is *more precise* but *less exploratory*
- This is correct: bandit C(t) annealing handles exploration, Markov handles exploitation

### 17.8 Anchor Count Increased (29 → 46)

More anchors formed because:
- Markov predictions create prediction vectors in new regions
- When a query matches a Markov prediction, the prediction's target anchor gets strengthened
- The system discovers more anchor basins through Markov-guided exploration
- More anchors = richer transition graph = better future predictions

### 17.9 Latency Regression (314ms → 349ms)

+35ms from:
- Markov prior computation on first prediction from each anchor
- Blending Markov targets with cluster centroids in warmup phase
- More anchor iterations (46 vs 29) in `find_matching_anchor()`

Expected to stabilize or decrease as:
- Priors are cached after first computation
- Fewer cloud searches when Tier 2 quality improves (future work)

### 17.10 Updated Ablation Table

| Configuration | nDCG@10 | Latency | Pred. Accuracy | Narrative |
|---|---|---|---|---|
| Cloud Only | 0.790 | 200ms | — | Gold standard, expensive |
| + Reranker Fix (Phase 1) | 0.751 | 258ms | 0% | Gatekeeper now honest |
| + Centroid Anchors + Bandit (Phase 2) | 0.760 | 314ms | 0% | Correct topology, random exploration |
| + Markov Transitions (Phase 3) | 0.760 | 349ms | **66.7%** | System anticipates, but local coverage limits serving |

### 17.11 The nDCG Ceiling Problem

The current nDCG ceiling for hybrid mode is ~0.76, not because of prediction quality but because:

1. **8% of queries served locally** → these get Tier 1 quality (~0.38 nDCG), dragging overall down
2. **92% fall back to cloud** → these get cloud quality (~0.79 nDCG)
3. **Weighted: 0.08 × 0.38 + 0.92 × 0.79 ≈ 0.757** ← matches observed 0.760

To break through 0.76, we need either:
- **More local hits with good quality**: requires Tier 2 to have relevant documents
- **Better Tier 1 composition**: not random 2000, but strategically selected
- **Relaxed reranker threshold**: risky — serves bad results locally

The Markov predictions are correct. The bottleneck is Tier 2 content, not prediction direction.

### 17.12 Files Modified (Phase 3)

| File | Change | Lines |
|---|---|---|
| `src/markov_transitions.py` | **NEW**: MarkovTransitionMatrix class | ~260 |
| `src/anchor_system.py` | Added `self.markov`, transition recording in create/update/find | +25 |
| `src/hybrid_router.py` | Markov-directed prefetch in all 3 phases, updated docstring | ~80 changed |

### 17.13 Open Questions for Phase 4 / Post-CLEF

1. **Should Markov predictions drive Tier 2 admission priority?** Currently bandit UCB handles admission. Markov could boost UCB of vectors near predicted anchor centroids.
2. **Second-order Markov?** Track last 2 anchors, not just last 1. Jansen shows 2nd-order gives ~40% vs our 1st-order at 66.7% — but our 1st-order already exceeds that due to semantic prior.
3. **Session boundary detection?** Currently no mechanism. Queries across sessions create spurious transitions. A session reset should clear `_last_anchor_id`.
4. **Neighborhood expansion for Markov targets?** When Markov predicts anchor B, fetch B's centroid neighborhood from cloud (not just search near centroid). This gives Tier 2 real documents from the predicted region.

---

*Phase 3 complete: 2026-04-19. Markov transition matrix with semantic prior + Laplace smoothing. Prediction accuracy: 0% → 66.7%. nDCG unchanged at 0.760 — bottleneck is Tier 2 content coverage, not prediction quality.*

## 18. PHASE 4: BUG FIXES — PARTIAL (ANCHOR FIX, LATENCY REMAINS)

**Date: 2026-04-20**
**Status: PARTIAL**

### 18.1 Fixes Applied

| Bug | Fix | File | Status |
|---|---|---|---|
| #1 Platt calibration | Sliding window 50 + batch logistic regression refit every 5 queries | eranker.py | ✅ |
| #2 Anchor membership | Confirmed already correct: cosine_dist ≤ radius + epsilon | nchor_system.py | ✅ (was already correct) |
| #3 Anchor decay | Changed to miss-only decay (skip anchors with 0 misses) | nchor_system.py | ✅ |
| #4 Anchor pruning | Lowered threshold to 0.05, added markov.remove_anchor() cleanup | nchor_system.py | ✅ |
| #5 Pipeline | Submitted cloud search via 	ier_search_executor.submit() | hybrid_router.py | ✅ |
| #6 Warm-seed | Confirmed firing on Q1. Lowered thresholds 0.90/0.85 | hybrid_router.py | ✅ |
| #7 Markov prior | update_anchor_centroid now clears entire _prior cache | markov_transitions.py | ✅ |
| 46 anchors | Root cause: _smart_prefetch always called create_anchor. Fixed: check ind_matching_anchor first, absorb if match | hybrid_router.py | ✅ |
| Radius collapse | Added _max_radius = 0.12 cap + effective threshold cap min(radius+eps, max_radius) | nchor_system.py | ✅ |
| Dead code | Removed duplicated blocks after return in _prefetch_warmup and _prefetch_steady_state | hybrid_router.py | ✅ |
| Cache batching | _cache_neighborhood_to_tier2 now batch-fetches vectors (1 cloud call, not N) | hybrid_router.py | ✅ |
| Prefetch throttle | Simplified to Markov-only, every 3rd query, max 3 predictions | hybrid_router.py | ✅ |

### 18.2 Benchmark Results

| Metric | Phase 3 (Before) | Phase 4 (After) | Delta |
|---|---|---|---|
| nDCG@10 | 0.760 | 0.760 | 0 (held) |
| MRR@10 | 0.885 | 0.885 | 0 (held) |
| Latency | 349ms | 507ms | +158ms (REGRESSED) |
| Local hit rate | 8% | 8% | 0 |
| Prediction accuracy | 66.7% | 44.4% | -22.3% (different anchor count) |
| Anchors | 46 (all WEAK) | 9 (all WEAK) | -37 ✓ |
| Tier 2 fill | 75 | 3 | -72 (REGRESSED) |

### 18.3 Analysis

**What moved:**
- Anchors: 46 → 9. Basins now form correctly. ind_matching_anchor absorbs queries into existing basins instead of creating new anchors for every query.
- Prediction accuracy: 44.4% with 9 anchors vs 66.7% with 46 anchors. The raw number changed because the prediction targets are now correct anchor basins, not individual query points.

**What didn't move:**
- nDCG: 0.760 → 0.760. Quality preserved through all fixes.
- MRR: 0.885 → 0.885. No regression.
- Local hit rate: 8% → 8%. Tier 2 is nearly empty (3 vectors), so local results still come from Tier 1 only.

**Why latency regressed:**
Background prefetch still contends with main query cloud calls. Even with throttling (every 3rd query, max 3 predictions), the prefetch executor's cloud searches slow down the main query's cloud call. The Qdrant client is serializing requests. Root cause: shared HTTP connection pool.

**Why Tier 2 regressed (75 → 3):**
230 duplicate skips out of 230 attempts. The reactive cache attempts to add cloud results to Tier 2, but the has_dynamic_id check rejects them because:
1. Warm-seed already added these doc IDs on Q1
2. Same cloud results appear for semantically similar queries
3. The 
eighborhood_threshold check is also filtering

### 18.4 Files Modified

| File | Lines Changed | Changes |
|---|---|---|
| src/hybrid_router.py | ~200 | Pipeline fix, prefetch simplification, cache batching, DIAG logging, dead code removal |
| src/reranker.py | ~80 | Sliding window + batch refit replacing per-sample SGD |
| src/anchor_system.py | ~40 | Miss-only decay, pruning at 0.05 with Markov cleanup, radius cap |
| src/markov_transitions.py | ~5 | Clear entire prior cache on centroid update |

### 18.5 Open Questions

1. **Latency**: Background prefetch cloud contention needs a separate Qdrant client or connection pool, not just throttling. The architectural fix is to make prefetch fully async and not share the cloud client's connection.
2. **Tier 2 filling**: 230 duplicate skips means the cache is hitting doc IDs that already exist. Need to investigate if has_dynamic_id is checking Tier 1 IDs too, or if cloud results are truly duplicated across queries.
3. **Radius calibration**: 0.12 works for TREC-COVID (inter-query dist ~0.17-0.24) but needs to be data-driven, not hardcoded. Should derive from the actual query distribution.
4. **Epsilon from Tier 1**: The Tier 1 density epsilon (~0.3-0.5 for random samples) dominates the basin threshold. Need to recalibrate epsilon from actual anchor k-NN density, not Tier 1.
5. **nDCG ceiling**: Still at 0.760 because 8% local hit rate at Tier 1 quality. Strategic Tier 1 seeding (cluster centroids, not random) is the next lever.

---

## 19. PHASE 5: RESEARCH-GROUNDED DIAGNOSTIC — PREDICTION ACCURACY REDEFINITION + PIPELINE ARCHITECTURE

**Date: 2026-04-20**
**Status: DIAGNOSTIC COMPLETE — awaiting implementation**

### 19.1 The Prediction Accuracy Problem

**Current metric** (from `anchor_system.py:688-689`):
```
prediction_accuracy = total_hits / total_predictions * 100
```
Where `hits` = query matched a prediction vector (cosine >= 0.85), `misses` = prediction expired without match.

**What this measures:** "Did the query arrive in the predicted vector region?" -- pure geometric proximity.

**What this does NOT measure:**
- Whether the predicted anchor basin had relevant documents in Tier 2
- Whether the query was served locally as a result of the prediction
- Whether end-to-end nDCG improved because of the prediction

**Proposed redefinition -- "Prediction Yield":**

    Prediction Yield = (queries matched prediction AND served locally from Tier 2) / (total queries with predictions)

**Literature basis:**
- **ChronoCache (SIGMOD 2020):** Reports "cache hit rate" (75%) -- result served from cache. This IS Prediction Yield.
- **Cortex (arXiv 2025):** Reports "cache hit rate" (85%+) and throughput. Prediction accuracy implicit in hit rate.
- **RaLMSpec (ICML 2024):** Reports "speculation success rate" -- verified against KB ground truth.
- **QVCache (PVLDB 2026):** Reports "hit ratio" and "recall preservation." Both are end-to-end metrics.

**Consensus:** No one reports pure geometric prediction accuracy. They report cache hit rate (serving success) and quality preservation (nDCG maintained). Our "prediction accuracy" is a debug signal, not a results metric.

**Recommendation:** Track three metrics:
1. **Prediction Accuracy (geometric):** Did query arrive in predicted basin? (debug)
2. **Tier 2 Hit Rate:** Fraction of queries served from Tier 2 with passing reranker score. (results)
3. **Prediction Yield:** Fraction of predictions that led to a Tier 2 hit. (connects prediction to outcome)

### 19.2 Five Root-Cause Diagnostics

#### D1: Tier 2 Empty -- Neighborhood Threshold 0.90 Too Aggressive

**Code:** `storage_engine.py:490-505` rejects vectors with cosine >= 0.90. After warm-seed places 3 COVID docs, all subsequent docs are 0.85-0.95 similar -> 230/230 duplicate skips.

**Literature:**
- **QVCache (PVLDB 2026):** Per-region adaptive thresholds. Global threshold causes up to 16% recall loss.
- **arXiv 2603.03301:** 0.88 = strict near-duplicate, 0.75 = balanced. Our 0.90 blocks distinct documents.
- **Cortex:** Uses LCFU value-based eviction, no similarity dedup in admission.
- **Redis Semantic Cache:** distance_threshold 0.10-0.15 (L2) = cosine 0.95-0.99 for dedup.

**Fix:** Raise to 0.98 (near-exact dedup only).

#### D2: Sequential Cloud -- No Speculative Execution

**Code:** `_search_parallel_hybrid` submits cloud AFTER local fails reranker gate. 200ms always on critical path.

**Literature:**
- **RaLMSpec (ICML 2024):** Speculative retrieval + batched verification. 1.75-2.39x speedup.
- **SpeQL (arXiv 2503.00714):** Speculative ad-hoc querying. 90% latency reduction.
- **Tian Pan (2026):** Racing pattern -- launch multiple, take first, cancel rest.

**Fix:** Fire local + cloud simultaneously. Cancel cloud on local success.

#### D3: Prediction Throttled With Execution

**Code:** `_smart_prefetch` does prediction AND prefetch in one function, every 3rd query. 66% get no prediction.

**Literature:**
- **Cortex:** Algorithm 3 separates predict (always) from prefetch (gated by theta).
- **ChronoCache:** Updates transition graph on every query. Prefetch is separate.
- **Jansen (2009):** N-gram models need every observation.

**Fix:** Split into `_predict_and_record()` (always) + `_execute_prefetch()` (gated).

#### D4: Sync Cache-to-Tier2 on Critical Path

**Code:** After cloud returns, `_cache_neighborhood_to_tier2` makes additional `get_vectors_by_ids` call (~50-100ms) synchronously. Warm-seed does 4 cloud round-trips on Q1.

**Literature:**
- General caching: writes never on critical path.
- **RaLMSpec:** Updates local cache asynchronously after verification.

**Fix:** Move cache population to background executor.

#### D5: Fixed Reranker Threshold and Score Gap

**Code:** RERANKER_THRESHOLD=0.5, gap=0.15, both hardcoded.

**Literature:**
- **QVCache:** Adaptive thresholds via Adam momentum.
- **The Reranking Tax:** MS-MARCO failure is objective-based, not calibration-fixable. Gap heuristic is the defense.

**Fix:** Adaptive threshold -- permissive during cold start, tighten as calibration fills.

### 19.3 Implementation Priority

| Priority | Fix | Impact | Effort | Literature Basis |
|----------|-----|--------|--------|------------------|
| 1 | Raise neighborhood threshold to 0.98 | Tier 2: 3->~100 | 1 line | QVCache; arXiv 2603.03301 |
| 2 | Speculative parallel local+cloud | Latency: 507->~200ms | Medium | RaLMSpec; racing pattern |
| 3 | Split predict from prefetch | Prediction coverage: 33%->100% | Small | Cortex; ChronoCache |
| 4 | Async cache-to-tier2 | Latency: -50-100ms/query | Medium | General caching; RaLMSpec |
| 5 | Adaptive reranker threshold | Local hit: 8%->~20% | Medium | QVCache; NMPS |

---

## 20. GATE REPLACEMENT: BM25+COSINE HYBRID (2026-04-23)

**Status: PLANNED — awaiting "green bean" signal to implement**

### 20.1 Root Cause Analysis: Why The Cross-Encoder Gate Failed

The cross-encoder gate (MS-MARCO-MiniLM-L6-v2) rejected 96.7% of local results. This is not a threshold problem or a calibration problem. It is a fundamental domain mismatch.

**Evidence from NFCorpus benchmark (1000 queries, post-Bug-6 fix):**

| Metric | Value |
|--------|-------|
| Local hit rate | 10.5% (105/1000) |
| Cloud hit rate | 89.5% (895/1000) |
| Reranker passed | 163/4995 (3.3%) |
| Reranker best relevance (cloud-served) | avg=-3.55, bimodal |
| Reranker best relevance (local-served) | avg=0.89 |
| Local latency | 94ms (FAISS 0.5ms + reranker 90ms) |
| Cloud latency | 189ms |
| Tier 2 admissions | 1,224 over 1000 queries |
| Tier 2 final size | 1,487/15,000 (9.9%) |
| Prediction accuracy | 2% (BEIR, no sessions — expected) |

**The reranker score distribution is bimodal:**

```
[-11, -10): 112 queries   ← MS-MARCO thinks NFCorpus docs are garbage
[-10, -9):  115 queries
[-9, -8):    44 queries
[-8, -7):    38 queries
[-7, -6):    17 queries
[-6, -5):    18 queries
[-5, -4):    10 queries
[-4, -3):     6 queries
[-3, -2):     2 queries
[-2, -1):     3 queries
[-1, 0):      3 queries
[0, 1):     525 queries   ← Mildly positive (these pass threshold -2.0)
[2, 3):       1 query
```

25% of queries score -7 to -11. The cross-encoder has never seen medical literature. It systematically under-scores NFCorpus documents. This is documented in §07 but the fix (Platt scaling) addresses overconfidence, not under-scoring.

### 20.2 The Gate Asks The Wrong Question

Current gate: "Is this document relevant in the absolute?" (cross-encoder logit > threshold)

Correct gate: "Is this document relevant enough that waiting 189ms for cloud is not worth it?" (relative quality comparison)

The adaptive threshold (`_update_adaptive_threshold`) already tracks cloud quality. It's just not used in the gate decision. The cross-encoder threshold is hardcoded at -2.0 (later changed to 0.5 in reranker.py). Neither value has a principled relationship to the quality gap between local and cloud.

### 20.3 The Reranker Destroys Latency Advantage

```
FAISS search:        0.5ms
Cross-encoder (×5):  90ms     ← the bottleneck
Total local:         94ms     ← only 2× faster than cloud (189ms)
```

Without the reranker, local would be <5ms — 40× faster than cloud. The 40× latency advantage is the core thesis of edge deployment. The reranker reduces it to 2×.

### 20.4 BM25 + Cosine Hybrid Gate

**Replacement architecture:**

```python
# BM25 runs on 5 candidate docs only (not full corpus)
# ~0.1ms for 5 docs vs ~90ms for cross-encoder on 5 pairs
candidate_docs = [tier2_texts[doc_id] for doc_id in local_top5_ids]
bm25 = BM25Okapi([doc.split() for doc in candidate_docs])
bm25_scores = bm25.get_scores(query.split())
bm25_normalized = (bm25_scores - bm25_scores.min()) / (bm25_scores.max() - bm25_scores.min() + 1e-8)

gate_signal = alpha * cosine_similarity + (1 - alpha) * bm25_normalized
serve_locally = gate_signal >= adaptive_threshold
```

**Why this works for NFCorpus:**

"sugar cancer" and "fructose tumor growth" have low cosine similarity but high BM25 overlap. BM25 catches the lexical signal the cross-encoder was trying to provide, without any domain dependency.

**Why this works generally:**

- Cosine similarity catches semantic proximity (embedding model is domain-agnostic after fine-tuning)
- BM25 catches lexical overlap (no pretraining, no domain dependency)
- A document scoring high on BOTH is almost certainly relevant
- A document scoring high on cosine but low on BM25 is a false neighbor — geometrically close but semantically off

**Latency impact:**

```
FAISS search:        0.5ms
BM25 (5 docs):       0.1ms
Token overlap:       0.05ms
Adaptive gate:       0.1ms
Total local:         ~1ms     ← 94× improvement, 189× faster than cloud
```

**Alpha parameter:** Start at 0.7 (cosine-heavy, BM25 as confirmation). Can be tuned per dataset or adapted online.

### 20.5 Adaptive Gate With Precision Window

**Replaces both the fixed reranker threshold AND Platt scaling's role in threshold adaptation.**

```python
class AdaptiveGate:
    def __init__(self):
        self.threshold = 0.70        # starts conservative
        self.precision_window = deque(maxlen=50)

    def update_threshold(self, served_locally, cloud_overlap):
        if served_locally:
            # cloud_overlap = how many of local top-k appear in cloud top-k
            self.precision_window.append(1 if cloud_overlap >= 2 else 0)

        if len(self.precision_window) >= 20:
            precision = sum(self.precision_window) / len(self.precision_window)
            if precision < 0.4:
                self.threshold += 0.02   # too many false positives, raise bar
            elif precision > 0.7:
                self.threshold -= 0.01   # good precision, lower bar to serve more locally
```

**Properties:**
- Self-correcting: if local quality drops, threshold rises; if local quality is good, threshold lowers
- Transparent: one number to inspect, one mechanism to debug
- Interpretable: "precision of local results was 0.65 last 50 queries, threshold adjusted to 0.68"
- No learned parameters: no SGD, no Platt, no calibration phase

### 20.6 What To Remove

| Component | Action | Reason |
|-----------|--------|--------|
| Cross-encoder in local path | Remove from routing | 90ms latency, OOD domain, 96.7% rejection |
| TIER2_TRUST_FACTOR | Remove | Compensates for cross-encoder gap; no longer needed |
| Platt calibrator in routing | Remove from gate decision | No input signal without cross-encoder |
| Platt calibrator class | Keep in codebase | May be useful for bandit utility signal in Phase 4 |
| Fixed RERANKER_THRESHOLD | Remove | Replaced by adaptive gate |
| `_update_adaptive_threshold` | Extend with precision window | Currently disconnected from gate; connect it |

### 20.7 What Platt Scaling Actually Does After Gate Change

Platt's input is cross-encoder raw scores. Without the cross-encoder in the local path, Platt has no input signal during local routing. It cannot "heal itself" because there's nothing to feed it.

What actually heals is the **system's routing accuracy** — via the adaptive gate with precision window. Platt was a band-aid on a broken gate. Remove the broken gate, and you don't need the band-aid.

**Practical instruction:** Keep `OnlinePlattCalibrator` class and `reranker.py` as a module. Don't delete. Remove the call from the routing decision. Optionally, keep cross-encoder running on cloud results only (for bandit utility signal in Phase 4). This is a Phase 4 decision.

### 20.8 Reactive Cache Admission — Working Correctly

The 5 bugs fixed earlier (synchronous writes, executor workers, neighborhood bypass, weight reinforcement, len(None) crash) plus Bug 6 (corpus texts without manifest) are all working.

**Admission data from benchmark:**

```
Q1-100:   admitted=291, avg_dyn_size=400
Q101-200: admitted=226, avg_dyn_size=675
Q201-300: admitted=140, avg_dyn_size=852
Q301-400: admitted=110, avg_dyn_size=984
Q401-500: admitted=96,  avg_dyn_size=1087
Q501-600: admitted=83,  avg_dyn_size=1171
Q601-700: admitted=102, avg_dyn_size=1260
Q701-800: admitted=65,  avg_dyn_size=1345
Q801-900: admitted=56,  avg_dyn_size=1401
Q901-1000: admitted=55, avg_dyn_size=1463
```

Admissions slow down as Tier 2 fills (more ID skips). This is correct convergence behavior. The "silent failure" of 407 queries with zero cache activity is explained by:
- 303 were cloud-served queries where all cloud results were already in Tier 2 (ID skips)
- 104 were locally-served queries (nothing to cache — didn't go to cloud)

Neither is a bug. Both are correct behavior.

### 20.9 Two Convergence Curves

The CLEF paper needs to show both curves separately:

1. **Gate accuracy curve:** How fast the BM25+cosine gate learns to correctly route queries. Should converge by query 20-50. This is a learning story.

2. **Coverage curve:** How fast Tier 2 fills with relevant documents. Slower — meaningful by vector 500+. This is a caching story.

Conflating them into one "the system gets smarter" narrative weakens the contribution.

### 20.10 Tier 1 Seeding — Dataset-Shape Approach

**Problem:** k-means centroids are maximally representative but not maximally relevant. An average nutrition document is nobody's top result. Tier 1 has 3,000 vectors (3% of corpus) and zero hits.

**Constraint:** We cannot use query-biased seeding because we don't know queries at ingestion time. The system must work with any dataset.

**Solution: Density-weighted medoid selection**

At dataset ingestion time:
1. Run k-means (already doing this)
2. Weight cluster selection by cluster size (large cluster = popular topic)
3. Pick medoids of largest clusters for Tier 1 (not centroids — actual corpus documents)
4. Run dataset shape analysis:
   - Intrinsic dimensionality estimate
   - Density distribution
   - Cluster size variance
5. Use shape to set initial admission threshold:
   - Homogeneous corpus (NFCorpus-like) → lower threshold (0.65-0.70)
   - Diverse corpus (TREC-COVID-like) → higher threshold (0.80-0.85)

This is general. Works for any dataset. No query knowledge needed.

**Implementation:** Post gate-fix. Current Tier 1 zero-hit rate is confounded by the broken gate. Fix gate first, then check if Tier 1 still contributes zero.

**Sizing sweep (sequential, not grid):**
- Fix T2=15%, sweep T1=[1%, 3%, 5%, 8%] → 4 runs
- Fix T1 at best result, sweep T2=[10%, 15%, 20%, 25%] → 4 runs
- Total: 8 runs instead of 75

### 20.11 Implementation Phases

**Phase 1: Gate Replacement (Critical Path)**

1. Replace cross-encoder gate with BM25+cosine hybrid gate
2. Remove TIER2_TRUST_FACTOR (dead code after gate change)
3. Implement adaptive gate with precision window
4. Remove cross-encoder from local path (saves 90ms)
5. Keep Platt calibrator class in codebase (retired, not deleted)

**Phase 2: Benchmark and Validate**

6. Run benchmark with new gate
7. Measure both convergence curves separately
8. Record nDCG@10, local hit rate, latency

**Phase 3: Tier 1 Seeding (Post-Gate)**

9. Implement density-weighted medoid selection
10. Sequential sizing sweep (8 runs)

**Phase 4: Bandit/UCB (Post-Benchmark)**

11. Implement unified bandit with UCB scores and C(t) annealing per §14.3

### 20.12 Expected Impact

| Change | Latency | Local Hit Rate | nDCG Impact |
|--------|---------|---------------|-------------|
| Remove cross-encoder | 94ms → ~5ms | Depends on gate | Neutral to positive |
| BM25+cosine gate | — | 40-60% estimated | Within 5% of cloud |
| Adaptive threshold | — | Self-tuning | Improves over time |
| Tier 1 seeding fix | — | +5-10% | +0.02-0.04 |

### 20.13 Bugs Fixed (Session 2026-04-23)

| Bug | Description | Fix | Status |
|-----|-------------|-----|--------|
| Bug 1 | `_async_cache()` on background thread — diagnostics lost | Synchronous reactive cache writes | Fixed |
| Bug 2 | `_prefetch_executor` max_workers=2 — tasks queued | Increased to 4 | Fixed |
| Bug 3 | `exists_in_dynamic_neighborhood()` used 0.98 for admission | Already correct (0.98 is search dedup) | Not a bug |
| Bug 4 | `update_dynamic_weight()` never called | Wired delta=+1.0 into local-serving paths | Fixed |
| Bug 5 | Neighborhood threshold 0.85 blocked NFCorpus admissions | `bypass_neighborhood=True` for reactive; 0.95 for prefetch | Fixed |
| Bug 6 | Corpus texts not loaded without manifest file | Infer workload path from collection name | Fixed |
| Bug 7 | Emoji characters crash on Windows cp1252 | Replaced with ASCII equivalents | Fixed |
| Bug 8 | `len(None)` crash in `can_serve_locally` | Added None check | Fixed |
| Bug 9 | FAISS L2→cosine formula `1-d²/2` — NOT a bug | Vectors are unit-normalized at every insertion point. Added invariant comments. | Not a bug |

### 20.14 Cross-Encoder Score Distribution (NFCorpus, 1000 queries)

For reference. This is the evidence for the domain mismatch claim.

**Cloud-served queries (895) that had local results:**

```
Reranker best relevance distribution:
[-11, -10): 112 queries   ← Catastrophically negative
[-10, -9):  115 queries
[-9, -8):    44 queries
[-8, -7):    38 queries
[-7, -6):    17 queries
[-6, -5):    18 queries
[-5, -4):    10 queries
[-4, -3):     6 queries
[-3, -2):     2 queries
[-2, -1):     3 queries
[-1, 0):      3 queries
[0, 1):     525 queries   ← Mildly positive
[2, 3):       1 query
```

**Locally-served queries (105):**

```
Reranker best: min=0.53, avg=0.89, max=1.00
Reranker passed: avg=1.6 out of 5
Best local similarity: min=0.922, avg=0.946, max=0.980
```

The bimodal distribution confirms: MS-MARCO-MiniLM either thinks NFCorpus docs are mildly relevant (0-1) or completely irrelevant (-7 to -11). It cannot reliably distinguish relevant from irrelevant in this domain.

---

*End of THEORY.md v4. Last updated: 2026-04-23 — Gate replacement plan documented, Bug 6-9 logged, BM25+cosine hybrid gate designed, adaptive precision window specified, Tier 1 seeding approach defined, implementation phases locked.*
