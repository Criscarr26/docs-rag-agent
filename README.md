# Docs RAG Agent

Ask questions about company documents and get short answers that show where each fact comes from. Everything runs on your own
computer: the documents, the search, the history and, with Ollama, the language model.

It is an individual project, written from scratch. The company, its documents and the questions are **synthetic**: Caribe Home
Services does not exist.

![The web page with an answer, its source and the steps of the agent](docs/screenshot.png)

## What it does

- **Reads Markdown, text and PDF.** You can add, replace and remove documents from the web page, the API or the command line.
- **Searches in two ways and joins the results:** BM25 (exact words) and embeddings (words that appear together).
- **Answers with citations that the program checks.** A citation of a source that does not exist is removed, and an answer without
  citations is not accepted.
- **Checks the numbers.** If a number is not in the sources, in a tool or in the question, the model must correct it. If it
  insists, you see a warning.
- **Refuses** when the documents do not have the answer.
- **Has an agent with tools** for prices, arithmetic, dates and new searches, with limits and a visible trace of every step.
- **Remembers the conversation,** also after restarting. A short question such as "And for a washer?" uses the previous one.

## Two engines

| Engine | What it is | Use |
|---|---|---|
| `ollama` | A real language model on your computer. Tested with `qwen2.5:7b` | Real answers |
| `offline` (default) | **Not a language model.** It copies the most similar sentences and chooses tools with regular expressions | Tests and demonstration without installing a model |

The web page, the API and the results always show which engine wrote the answer.

## Installation

You need Python 3.11 or later.

```bash
git clone https://github.com/Criscarr26/docs-rag-agent.git
cd docs-rag-agent
python -m venv .venv
.venv\Scripts\activate          # Linux and macOS: source .venv/bin/activate
python -m pip install -e .
```

Index the sample documents and open the web page:

```bash
python -m docs_rag_agent index
python -m docs_rag_agent serve
```

The page is at <http://127.0.0.1:8000>.

To use a real model, install [Ollama](https://ollama.com), download the model (4.7 GB) and choose the engine:

```bash
ollama pull qwen2.5:7b
python -m docs_rag_agent --llm ollama serve
```

The settings are environment variables. They are explained in [.env.example](.env.example).

## Examples

These are real outputs with `qwen2.5:7b`.

```text
$ python -m docs_rag_agent --llm ollama ask "How long is the warranty on a new compressor?"
The warranty on a new compressor is 12 months [1].
  [1] warranty-policy.md > Parts warranty

Steps:
  search  'How long is the warranty on a new compressor?': 4 results
  model   answer (28.6 s)
```

A question that needs the fee table and a calculation:

```text
$ python -m docs_rag_agent --llm ollama agent "How much does an emergency washer repair cost in Santo Domingo Este for someone over 65?"
The emergency repair of a washer in Santo Domingo Este for someone over 65 costs RD$2,860. This includes RD$2,200 for labor, an RD$880 emergency surcharge, and a RD$220 discount for being over 65. The visit fee is not charged if the repair is approved during the visit. [1] [2]
  [1] service-areas-and-fees.md > Zones and visit fees
  [2] service-areas-and-fees.md > Discounts

Steps:
  search  'How much does an emergency washer repair cost in Santo Domingo Este for someone over 65?': 4 results
  model   call tools (34.0 s)
  tool    repair_quote({"appliance": "washer", "zone": "B", "emergency": true, "over_65": true, "service": "repair"}) -> {'currency': 'DOP', 'labor': 2200, 'emergency_surcharge': 880, 'senior_discount': -220, 'visit_fee': 0, 'total': 2860, 'note': 'Parts are quoted separately. The visit fee is not charged if the repair is approved during the visit.'}
  model   answer (31.9 s)
```

Other commands:

```bash
python -m docs_rag_agent index manual.pdf notes.md        # add your own files
python -m docs_rag_agent search "gas leak" --method bm25  # see only the sections found
python -m docs_rag_agent ask "And the deposit?" --conversation IDENTIFIER
python -m docs_rag_agent evaluate                         # measure the search
```

## API

| Method and path | Use |
|---|---|
| `GET /health` | State, engine and size of the index |
| `GET /documents`, `POST /documents`, `DELETE /documents/{name}` | List, upload (form field `file`) and remove |
| `POST /documents/samples` | Load the synthetic documents |
| `POST /search` | `{"question": "...", "k": 4, "method": "hybrid"}` |
| `POST /ask`, `POST /agent` | `{"question": "...", "conversation": null}` |
| `GET /conversations`, `GET` and `DELETE /conversations/{id}` | History |

The errors have a clear message: 422 for a document or question that is not valid, 404 for something that does not exist, 413 for a
large file and 503 when the model is not available. The complete description is at `/openapi.json`.

## Results

### Search

40 test questions: 30 with an answer in the documents and 10 without it. The index has 14 documents and 98 chunks.

| Method | Right section first | Right section in the first 4 | MRR |
|---|---|---|---|
| BM25 | 93.3 % | 100 % | 0.967 |
| Vectors | 90.0 % | 100 % | 0.950 |
| Hybrid | 93.3 % | 100 % | 0.967 |

In this small collection the hybrid search is as good as BM25 in the test. It was better with the 24 development questions, which
use more informal words: the right section was in the first 4 results in 93.8 % of them, compared with 87.5 %.

### Answers

| Test | Offline rules | `qwen2.5:7b` |
|---|---|---|
| Correct answers to the 30 questions with an answer | 27 | 28 |
| Correct refusals of the 10 questions without an answer | 1 | 10 |
| Correct results in 20 tasks of the agent | 7 | 19 |
| Right tool in the same 20 tasks | 16 | 18 |

The offline engine looks good in the first row because the check only searches for the expected words, and it copies complete
sentences. The second row shows why a language model is needed: the rules do not know when to refuse.

With the model on the CPU of a laptop, an answer took 19 seconds on average and a task of the agent 42. Inside a
conversation it can take more than two minutes, as the screenshot shows. All the answers are in
[evaluation/results](evaluation/results).

### How the settings were chosen

Each result comes from one run, with temperature 0 and a fixed seed. The instructions of the agent were adjusted with other questions, and
12 of its 20 tasks were also used to find errors in an earlier version (11 of 12 were correct); the last 8 were new.

The minimum evidence (0.15) and the size of the vectors (64) were chosen with the 24 development questions, which are not in the test.
The first version used a threshold of 0.45, and the test showed that it rejected 5 valid questions. Then the rule changed: the threshold
must accept every development question with an answer, because the model can still refuse later.

Repeat the evaluation with:

```bash
python -m docs_rag_agent evaluate                                  # search, seconds
python -m docs_rag_agent --llm ollama evaluate --answers --agent   # with the model, about half an hour
```

## Tests

```bash
python -m pip install -e ".[dev]"
pytest
ruff check .
```

There are 178 tests. They cover damaged and protected PDFs, file names with folders, the formulas of the search, the prices compared
with the document, invalid calls to tools, hidden orders in documents, failures of the model, requests from other web pages and the
reproduction of the published search results. They do not need Ollama.

## Project structure

```text
data/company/        14 synthetic documents (13 Markdown and 1 PDF)
data/fees.json       fees used by the quote tool
docs/                architecture and screenshot
evaluation/          questions, tasks of the agent and results
scripts/             creation of the PDF document
src/docs_rag_agent/
  ingest.py          documents to chunks
  retrieval.py       BM25, vectors and fusion
  store.py           SQLite: documents and conversations
  llm.py             Ollama and offline engines
  rag.py             prompt, citations and checks
  tools.py           tools and their validation
  agent.py           loop of the agent
  assistant.py       joins everything for the API and the command line
  api.py, web/       HTTP API and web page
  evaluation.py      metrics
tests/               automated tests
```

The design and its reasons are in [docs/architecture.md](docs/architecture.md).

## Limitations

- A citation proves that the section exists, not that the model understood it. In one trial with two questions together, the model said that
  the operations manager approves a refund of RD$9,000; the cited section says that it is a supervisor. The same question alone was
  answered correctly. Read the source before an important decision.
- The agent can skip a tool that it needs. In the failed task, it gave the visit fee (RD$1,200) as the price of a repair (RD$2,520).
- The search is designed for English. The embeddings do not relate different languages, or synonyms that never appear together.
- The documents and the questions were written by the same person, and they are few. Real documents will be more difficult.
- The test of the written answers looks for expected words. It is not a complete review of the quality.
- The filter of hidden orders uses patterns and can miss some. The tools cannot change anything, so the damage is limited to a bad answer.
- There is no OCR for scanned PDFs, and tables inside a PDF are read as plain text.
- It is for one person on their own computer. It has no user accounts.

## Next steps

- Compare the LSA vectors with a neural embedding model served by Ollama.
- Show the answer while the model writes it.
- Test with public documents written by other people.

## License

[MIT](LICENSE)
