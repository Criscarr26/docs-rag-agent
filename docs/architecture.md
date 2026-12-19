# Architecture

The project runs on one computer. There is one process, one SQLite file and, optionally, a local Ollama server.

```mermaid
flowchart LR
    subgraph Interfaces
        WEB[Web page]
        CLI[Command line]
    end
    WEB --> API[api.py<br>FastAPI]
    API --> APP[assistant.py]
    CLI --> APP
    APP --> ING[ingest.py<br>MD, TXT, PDF to chunks]
    APP --> STORE[(store.py<br>SQLite)]
    APP --> RET[retrieval.py<br>BM25 + vectors + fusion]
    APP --> RAG[rag.py<br>one search, one answer]
    APP --> AGENT[agent.py<br>loop with tools]
    AGENT --> TOOLS[tools.py]
    RAG --> LLM[llm.py]
    AGENT --> LLM
    LLM --> OLLAMA[Ollama<br>qwen2.5:7b]
    LLM --> OFFLINE[Offline rules<br>not a language model]
```

## From a file to the index

1. `safe_name` removes folders from the name and accepts only `.md`, `.txt` and `.pdf`.
2. `read_sections` extracts the text. Markdown is divided by headings, ignoring the ones inside code blocks. A PDF has one
   section for each page. Empty, damaged, protected, scanned and very large files return an explanation.
3. `split_text` groups paragraphs, lists and tables up to 900 characters. Consecutive chunks share up to 150 characters.
4. The chunks are saved in SQLite in one transaction, so an error never leaves half of a document.
5. The index is kept in memory. It is built again when the list of documents and their SHA-256 changes, also when another
   process made the change.

Each chunk has a stable identifier, for example `warranty-policy.md#3.1`: document, section and part.

## Search

| Step | What it does |
|---|---|
| Tokens | Lower case, no accents, no stopwords, light English stemming |
| BM25 | Implemented in this project, with `k1 = 1.5` and `b = 0.75` |
| Embeddings | TF-IDF reduced to 64 dimensions with truncated SVD (latent semantic analysis), fitted on the documents |
| Vector search | Exact cosine similarity with NumPy |
| Hybrid | Reciprocal rank fusion of both lists, with the constant 60 |
| Evidence | Share of the words of the question, weighted by rarity, that appear in the chunk |

Exact search is enough here: with hundreds or thousands of chunks, comparing all the vectors takes milliseconds. A vector
database would be useful with a much larger collection.

## Answer with one search (`ask`)

```mermaid
sequenceDiagram
    participant U as User
    participant R as rag.py
    participant S as retrieval.py
    participant M as Model
    U->>R: question
    R->>S: search (a short follow-up adds the previous question)
    S-->>R: 4 chunks with their evidence
    alt evidence below 0.15
        R-->>U: refusal, without calling the model
    else
        R->>M: rules, last messages, numbered sources, question
        M-->>R: text with [n]
        R->>R: check citations and numbers
        opt something is wrong
            R->>M: one correction
        end
        R-->>U: answer, citations and steps
    end
```

The program, not the model, decides if an answer is accepted:

- Citations of sources that do not exist are removed. An answer without any valid citation is corrected once and then refused.
- Every number must appear in the sources, in the result of a tool or in the question. If it does not, the model gets one
  correction. If the number is still there, the user sees a warning.

## Agent (`agent`)

The agent starts with the same search, so simple questions need only one call to the model. Then the model can call tools:

| Tool | Use |
|---|---|
| `search_documents` | Search again with other words. The new chunks continue the numbering of the sources |
| `repair_quote` | Price of a visit or repair, with the rules of the fee policy |
| `calculator` | Arithmetic, evaluated from its syntax tree without `eval` |
| `days_until` | Days between today and a date |

Limits of the loop:

- At most 4 steps with tools. The last turn has no tools, so it always ends with an answer or a refusal.
- The arguments are validated with JSON Schema before running. Errors go back to the model, which can correct them.
- A repeated call is not executed again.
- If the model refuses without trying any tool, it receives one short request with only the question and the tools, and
  it must choose one. With many sources in front of them, small models refuse too easily.
- A tool that failed does not support an answer.

## Security

| Risk | Protection |
|---|---|
| Orders hidden in a document | Sentences that address the assistant are removed and the user is told. The rules say that sources are data. All the tools are read-only, so an order that is not detected cannot change anything |
| A document that imitates the format of the prompt | The tags of the sources are neutralized inside texts and questions |
| Code in the calculator | Only numbers and six operators, with limits for powers and results |
| Other web pages that send requests to the local server | The `Origin` and `Host` headers are checked. The server only listens on 127.0.0.1 |
| HTML inside documents or answers | The page only writes text. A content security policy blocks external resources and inline scripts |
| Very large files | Limits for the request, the file and the pages of a PDF |

The filter of hidden orders is a list of patterns. It reduces the risk, but it can miss an order with other words. The second
protection, tools without side effects, does not depend on it.

## Decisions

- **SQLite and NumPy instead of a vector database.** One file, nothing to install, and the search is exact and reproducible.
- **LSA instead of neural embeddings.** It needs no download and every test gives the same result. The cost is that it only knows
  the words of the documents: it does not relate synonyms that never appear together, or different languages.
- **Offline engine with another name.** It makes the tests and the demonstration possible without a model. The interface, the API and
  the results always show that it is not a language model.
- **One local user.** There are no accounts or permissions. Publishing the server on a network would need them first.
