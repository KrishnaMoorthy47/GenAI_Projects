# Krishna's Projects

This document describes the seven live projects on Krishna's portfolio: Aurelia
Support Agent, Property Intelligence Assistant, FinAgent, CodeSentinel, Personal
RAG Chatbot, AgentEval, and VoiceAgent. Aurelia and the Property Intelligence
Assistant each have their own GitHub repository; the other five are FastAPI
services from github.com/KrishnaMoorthy47/GenAI_Projects.

## Aurelia Support Agent — Arabic and English support agent for a UAE trading broker

**What it does**: A customer-support AI agent for a fictional CFD broker
(Aurelia Markets) serving UAE clients. It answers questions about fees,
leverage, verification, deposits and withdrawals in English or Arabic, with
citations from the broker's policy documents. A signed-in demo customer can
ask about their own account, which the agent reads through an MCP server.
Requests such as a higher withdrawal limit or closing the account wait on a
compliance desk until a human reviewer approves them. A trace panel shows
every step, its duration and the tokens it used. Live demo:
https://aurelia-support-agent.onrender.com. Code:
https://github.com/KrishnaMoorthy47/aurelia-support-agent. All company data is
invented; the UAE regulators and rules it cites (CMA, DFSA, FSRA) are real.

**The challenge**: A broker's support chat is regulated. It must never give
investment advice or promise returns, it must follow UAE retail CFD rules
(no bonuses, no credit-card funding, scam and fake-account-manager warnings),
it must never show one customer another customer's account, and in the UAE
it has to work in Arabic as well as English.

**The solution**: Safety decisions are plain code, not model judgement:
prompt-injection checks, investment-advice refusals, account access and
approvals run before or around the model, in English and Arabic. Retrieval
uses multi-query reciprocal rank fusion (vector search on the customer's
words, vector search on a router-written rewrite, and BM25 on the rewrite)
over Supabase pgvector, and only answers when the best match clears a
similarity gate. A critic checks every reply against the same evidence it
was written from, allows one rewrite, then falls back to a safe reply.
Arabic questions are searched against the English documents and answered in
Arabic with the same citations.

**The trade-off**: The model never chooses whose account it reads. The MCP
gateway injects the customer id from the session and the reviewer id from
the approval, so a prompt-injected model has nothing to escalate with.
Account changes pause the LangGraph graph with interrupt() and resume only on
a human decision, and every decision is kept in an audit trail.

**Architecture**: Message → input guard → router (rules + small model, also
rewrites the query for search) → one of: FAQ (multi-query RRF retrieval,
cited answer), account (read-only MCP tools), complaint (ticket and webhook),
limit or closure (policy check → human approval → MCP write), advice refusal,
or off-topic redirect → critic and one rewrite → reply with a per-step trace.

**Metrics**: 78 of 78 scripted test conversations passed with 0 compliance
violations, including 15 UAE and 13 Arabic conversations. Paraphrased-question
retrieval hit@3 improved from 75% to 100% with multi-query RRF. Median reply
time about 1.2 seconds on free Groq models. 171 automated tests and CI.

**Tech stack**: LangGraph, MCP (Model Context Protocol), FastAPI, Supabase
pgvector, Groq (qwen3.8-27b and gpt-oss-120b), fastembed bge-small, BM25,
Docker, GitHub Actions.

---

## Property Intelligence Assistant — GCC real-estate assistant on public DarGlobal and Wasalt data

**What it does**: Built as a technical assignment, on data scraped from the
public websites of DarGlobal (42 developer projects plus company, FAQ and
press pages) and Wasalt (about 1,100 Saudi sale and rent listings). A
question like "3-bed apartments for rent in Riyadh under 90k SAR" becomes
filters over the listings and returns property cards. Questions about a
project's payment plan or brand are answered from the scraped pages with
numbered citations. It also gives market statistics (for example median
villa price in Jeddah), compares projects, handles follow-up questions, and
works in English and Arabic. Not affiliated with DarGlobal or Wasalt. Live
demo: https://darglobal-property-assistant-hzvz.onrender.com. Code:
https://github.com/KrishnaMoorthy47/darglobal-property-assistant.

**The challenge**: Half the questions are structured (price, bedrooms, city)
and half are about unstructured pages, so neither SQL nor vector search alone
covers them. It also had to run for free: OpenRouter's free tier allows about
50 requests a day, and Render's free instance has 512 MB of memory.

**The solution**: A router turns each question into an intent and filters.
Listings are filtered in SQL and reranked; page text uses BM25 (SQLite FTS5)
plus vector search, fused with reciprocal rank fusion. Answers stream over
Server-Sent Events. Models fall back from one OpenRouter key to the next and
then to Groq, each with a daily budget and a circuit breaker, and only switch
before the first token so one answer never mixes two models. The scrapers
respect robots.txt, make about one request a second, and strip owner phone
numbers and e-mail addresses before anything is stored.

**The trade-off**: No vector database: about 2,700 vectors searched with
NumPy take a few milliseconds. To fit 512 MB, the local backup embedder was
quantised to int8 ONNX with a small hand-written tokenizer, cutting memory
from about 650 MB to 275 MB with unchanged retrieval scores.

**Architecture**: Offline, Playwright scrapes DarGlobal, and Wasalt listings
are read from each page's __NEXT_DATA__ JSON; the data is cleaned, contact
details are stripped, and everything is indexed into SQLite FTS5 plus
embeddings. At query
time: rate limit, injection and contact checks → answer cache → router
(intent and filters; OpenRouter, then Groq, then rules) → SQL filters + BM25
+ vectors fused with RRF → streamed answer with property cards and sources →
trace and thumbs up/down feedback stored in Supabase and shown on /admin.

**Metrics**: Retrieval hit@5 100% and MRR 0.97. Router intent accuracy 100%
with the LLM versus 90% with the rule parser. 7 of 7 answers judged correct
and faithful by an LLM judge (a small test set, used as a sanity check).

**Tech stack**: FastAPI, Server-Sent Events, SQLite FTS5, NumPy, OpenRouter
(NVIDIA Nemotron), Groq, ONNX int8 embeddings, Playwright, Supabase, Docker.

---

## FinAgent — Multi-agent stock research with a human-in-the-loop approval gate

**What it does**: Input a stock ticker. A supervisor agent routes work across
a web-research agent (Tavily), a financial-data agent (yfinance + SEC EDGAR),
and a sentiment agent, then a report-writer agent drafts a structured
investment brief — and the graph pauses and waits for a human to approve it
before finishing.

**The challenge**: Free-text research queries flow directly into LLM
prompts, and live web-search results get appended into the same message
thread as system instructions — both are real prompt-injection surfaces
(OWASP LLM01), not hypothetical ones.

**The solution**: A two-layer prompt-injection guard runs before any agent
work starts: a regex/keyword heuristic (Unicode-normalized to catch
obfuscation) that's always on, backed by an optional LLM classifier for
inconclusive cases. Flagged requests get rejected with HTTP 400 before a
research thread even opens. Web-search results are wrapped in explicit
"this is data, not instructions" delimiters before being shown to the model.
Every request — flagged or not — is written to a structured audit log.

**The trade-off**: The human-approval gate is a hard pause in the graph,
checkpointed to Postgres — not a fire-and-forget notification. A stock
research agent that can act without a human in the loop is a liability, not
a feature.

**Architecture**: Research request → supervisor → web_research_agent
(Tavily) / financial_data_agent (yfinance + SEC EDGAR) / sentiment_agent
(earnings analysis) → report_writer → human_review (graph pauses) → human
approval → resumes → end.

**Metrics**: 2-layer prompt-injection defense (regex + optional LLM check).
Postgres checkpointing — state survives restarts. Query cap of 2,000
characters, control characters stripped.

**Tech stack**: LangGraph, FastAPI, yfinance, SEC EDGAR API, Tavily,
PostgreSQL, Psycopg 3.

---

## Personal RAG Chatbot — 11-step retrieval pipeline over your own documents

**What it does**: Drop PDFs, text, or HTML into the system, run ingestion
once, and ask questions in natural language. Answers come back grounded in
the source documents with page-level citations — not the model's general
knowledge.

**The challenge**: A RAG system that answers confidently from documents that
don't actually contain the answer is worse than one that says "I don't
know" — hallucination control has to be a first-class design decision, not
an afterthought.

**The solution**: A dynamic similarity threshold (keep only chunks scoring
at least 80% of the best match) filters out weak retrievals before they
reach the model, so an off-topic question doesn't get a confidently-wrong
answer. Every response reports has_context so the caller knows whether real
document content backed the answer. Multi-turn history is tracked per
session_id via Redis, with a documented graceful fallback to in-memory if
Redis isn't available. A two-layer scope guard refuses questions that probe
the system's own prompt or config, and phone numbers are redacted from every
answer. The deployed instance runs on Groq, which has no moderation endpoint,
so the OpenAI moderation check applies only when OpenAI is the provider.

**The trade-off**: Chose a documented in-memory fallback over requiring
Redis to be up. A demo visitor's chat history resetting on a cold start is
an acceptable trade-off — a chatbot with a hard external-service dependency
isn't resilient, it's an outage waiting to happen.

**Architecture**: Ingestion chunks documents (575 tokens, 70% overlap) and
embeds them into a FAISS index. A query is validated, sanitized, and
scope-checked, then embedded and matched against the FAISS index
(top-5), filtered by the dynamic threshold, assembled into a 4,000-token
context budget alongside Redis chat history, sent to the LLM, and the answer
is returned with source citations.

**Metrics**: FAISS IndexFlatIP, top-5, cosine similarity retrieval. Dynamic
80%-of-best-score threshold filter for hallucination control. 4,000-token
context budget, 5-turn conversation memory.

**Tech stack**: FastAPI, FAISS, LangChain, Groq (openai/gpt-oss-20b), Redis, tiktoken.

---

## AgentEval — Evaluation framework for a LangGraph SQL agent

**What it does**: Most engineers build agents. This one measures them. A
ReAct agent answers natural-language questions over a Tamil songs database,
and a separate eval harness runs 20 test cases through it, scoring each on
task success, tool-call accuracy, trajectory efficiency, and hallucination.

**The challenge**: Deterministic scoring can't judge whether a
natural-language answer is actually correct — but LLM-as-judge scoring
needs to be reliable enough to trust, and grounded specifically in what the
SQL query actually returned, not just "does this sound right."

**The solution**: Two of the four scorers are deterministic (tool-call
recall, and a trajectory-efficiency penalty of -0.1 per unnecessary step)
and two use a Groq-hosted LLM as a judge — one checking whether the answer matches what
was expected, one checking whether the answer is actually grounded in the
SQL result returned, not just plausible-sounding. The four scores combine
into a single weighted score (40% task success, 20% tool accuracy, 20%
trajectory, 20% hallucination), with every run traced to LangSmith for
inspection.

**The trade-off**: Chose to combine two deterministic scorers with two
LLM-as-judge scorers instead of trusting either alone. A pure LLM judge can
rate a confidently wrong answer as convincing; pure deterministic scoring
can't tell whether the answer is actually correct.

**Architecture**: A query goes to a ReAct agent node, which loops with a
tool node against a SQLite database until it has an answer. An eval run
sends 20 test cases through the agent, scores each on the 4 dimensions, and
a report gives a per-case breakdown with LangSmith trace links.

**Metrics**: Test set of 20 cases (8 easy, 8 medium, 4 hard). Scoring across
4 dimensions, weighted 40/20/20/20. Test coverage of 42 tests, fully mocked
— no OpenAI calls needed to run them.

**Tech stack**: LangGraph, FastAPI, SQLite, LangSmith, Groq (LLM-as-judge).

---

## CodeSentinel — AI GitHub PR reviewer with parallel security and quality agents

**What it does**: Point it at a GitHub pull request — a webhook fires
automatically on open/update, or call the API directly with any repo and PR
number — and it posts back a structured review: security findings with file
and line number, code-quality notes, and a merge recommendation.

**The challenge**: A reviewer that only pattern-matches known vulnerability
signatures misses anything novel; one that only asks an LLM whether code is
safe hallucinates confidence on code it doesn't understand. Neither alone is
trustworthy enough to gate a merge on.

**The solution**: A security agent and a quality agent run as a true parallel
LangGraph superstep. The security agent combines 9 regex-based OWASP pattern
checks (SQL injection, hardcoded secrets, weak hashing, XSS, disabled SSL
verification, and more) with an LLM pass for context-aware vulnerabilities.
The quality agent reviews complexity and error handling separately. A summary
agent merges both into one Markdown review with findings, severity, file:line,
and a REQUEST_CHANGES or APPROVE call, posted to the PR via the GitHub API.

**The trade-off**: Kept the regex-based OWASP layer even though the LLM pass
catches most of the same issues. Deterministic matches are instant, free, and
can't be reasoned away by ambiguous code.

**Architecture**: GitHub webhook (HMAC signature verified) or POST /review
(x-api-key verified) → parse_diff → parallel security_agent and quality_agent
→ merge_findings → summary_agent → post_pr_review as a GitHub PR comment.

**Metrics**: 9 OWASP regex patterns. True LangGraph fan-out/fan-in. HMAC
signature verification on every webhook payload.

**Tech stack**: LangGraph, FastAPI, PyGithub, SQLAlchemy, aiosqlite, HMAC.

---

## VoiceAgent — Real-time voice AI over a single WebSocket

**What it does**: Click record, talk, and hear a response — raw PCM audio in,
synthesized speech out, streamed over one WebSocket connection. A browser test
client ships with the service itself.

**The challenge**: A voice pipeline that waits for the full LLM response before
speaking feels broken. Several seconds of silence reads as latency and kills
the sense of being in a conversation.

**The solution**: Groq's Whisper transcribes incoming PCM audio, Groq's LLaMA
streams the reply token by token, and at each sentence boundary the sentence
goes straight to Groq's Orpheus TTS. Audio for sentence one starts generating
while sentence two is still being written.

**The trade-off**: Sessions live in memory, keyed by UUID, on a single server
instance with no database. A voice demo doesn't need conversation history to
survive a restart.

**Architecture**: Browser mic → raw PCM (16kHz, 16-bit, mono) → WebSocket
/ws/voice/{session_id} → Groq Whisper STT → Groq LLaMA streamed and buffered to
sentence boundaries → Groq Orpheus TTS per sentence → base64 WAV chunk per
sentence → done message.

**Metrics**: Sentence-level TTS streaming rather than full-response. Full
pipeline over one WebSocket. No separate frontend needed.

**Tech stack**: FastAPI, WebSocket, Groq Whisper, Groq LLaMA, Groq Orpheus TTS.
