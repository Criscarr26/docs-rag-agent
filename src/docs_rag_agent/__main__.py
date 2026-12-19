"""Command line: python -m docs_rag_agent index | search | ask | agent | evaluate | serve"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .assistant import Assistant, NotFound
from .config import ROOT, Settings
from .evaluation import agent_metrics, answer_metrics, choose_threshold, load_questions, search_metrics
from .ingest import IngestError
from .llm import LLMError
from .retrieval import METHODS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="docs_rag_agent", description="Answer questions about company documents")
    parser.add_argument(
        "--llm", choices=("offline", "ollama"), help="engine that writes the answers (default: DRA_LLM)"
    )
    parser.add_argument("--database", type=Path, help="SQLite file (default: data/assistant.sqlite3)")
    commands = parser.add_subparsers(dest="command", required=True)

    index = commands.add_parser("index", help="index files; without files, the sample documents")
    index.add_argument("files", nargs="*", type=Path)

    search = commands.add_parser("search", help="show the sections found, without writing an answer")
    search.add_argument("question")
    search.add_argument("--method", choices=METHODS, default="hybrid")

    for name, text in (("ask", "answer with one search"), ("agent", "answer with tools")):
        command = commands.add_parser(name, help=text)
        command.add_argument("question")
        command.add_argument("--conversation", help="identifier of a previous conversation")
        command.add_argument("--json", action="store_true", help="print the complete result")

    evaluate = commands.add_parser("evaluate", help="measure the search and the refusals")
    evaluate.add_argument("--answers", action="store_true", help="also check 40 written answers (slow with a model)")
    evaluate.add_argument("--agent", action="store_true", help="also check 20 tasks of the agent (slow with a model)")
    evaluate.add_argument("--output", type=Path, default=ROOT / "evaluation" / "results")

    serve = commands.add_parser("serve", help="open the web application on this computer")
    serve.add_argument("--port", type=int, default=8000)
    return parser


def run_index(assistant: Assistant, files: list[Path]) -> None:
    results = (
        [assistant.add_document(file.name, file.read_bytes()) for file in files] if files else assistant.add_samples()
    )
    for result in results:
        print(f"{'replaced' if result['replaced'] else 'added   '}  {result['name']}  ({result['chunks']} chunks)")
    print(f"The index has {len(assistant.store.documents())} documents and {len(assistant.store.chunks())} chunks")


def run_search(assistant: Assistant, question: str, method: str) -> None:
    hits = assistant.search(question, method=method)
    for position, hit in enumerate(hits, 1):
        place = f"{hit.chunk.document} > {hit.chunk.section}"
        print(f"{position}. {place}  (score {hit.score:.3f}, evidence {hit.evidence:.2f})")
    if not hits:
        print("No results")


def print_answer(result: dict[str, Any]) -> None:
    print(result["answer"])
    for citation in result["citations"]:
        print(f"  [{citation['number']}] {citation['document']} > {citation['section']}")
    print("\nSteps:")
    for step in result["trace"]:
        if step["type"] == "search":
            print(f"  search  {step['query']!r}: {len(step['results'])} results")
        elif step["type"] == "tool":
            print(f"  tool    {step['name']}({json.dumps(step['arguments'], ensure_ascii=False)}) -> {step['result']}")
        elif step["type"] == "model":
            print(f"  model   {step['decision']} ({step['ms'] / 1000:.1f} s)")
        else:
            print(f"  {step['type']:<7} {step['reason']}")
    print(f"Engine: {result['engine']}\nConversation: {result['conversation']}")


def show(line: str) -> None:
    print(line, flush=True)


def run_evaluation(assistant: Assistant, answers: bool, agent: bool, output: Path) -> None:
    settings, retriever = assistant.settings, assistant.retriever
    questions = load_questions(ROOT / "evaluation" / "questions.json", retriever)
    k, threshold = settings.top_k, settings.min_evidence
    chosen, sweep = choose_threshold(retriever, questions["development"], k)
    report = {
        "k": k,
        "threshold": threshold,
        "threshold_chosen_with_development_questions": chosen,
        "threshold_sweep": sweep,
        "search": search_metrics(retriever, questions["test"], k, threshold),
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "search.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"Threshold in use: {threshold}. Best threshold with the development questions: {chosen}\n")
    print(f"{'method':<8} {'recall@1':>9} {f'recall@{k}':>9} {'MRR':>6} {'accepted':>9} {'rejected':>9}")
    for method, row in report["search"].items():
        print(
            f"{method:<8} {row['recall@1']:>9.3f} {row[f'recall@{k}']:>9.3f} {row['mrr']:>6.3f} "
            f"{row['answerable_accepted']:>9} {row['unanswerable_rejected']:>9}"
        )
    results = {}
    if answers:
        results["answers"] = answer_metrics(retriever, assistant.llm, questions["test"], k, threshold, show)
    if agent:
        tasks = ROOT / "evaluation" / "agent_tasks.json"
        results["agent"] = agent_metrics(
            retriever, assistant.llm, tasks, settings.fees, k, threshold, settings.max_steps, show
        )
    for name, result in results.items():
        text = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
        (output / f"{name}-{settings.llm}.json").write_text(text, encoding="utf-8", newline="\n")
        print(f"\n{name}\n" + "\n".join(f"  {key}: {value}" for key, value in result.items() if key != "details"))


def main(arguments: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    options = build_parser().parse_args(arguments)
    try:
        assistant = Assistant(Settings.from_env(llm=options.llm, database=options.database))
        if options.command == "index":
            run_index(assistant, options.files)
        elif options.command == "search":
            run_search(assistant, options.question, options.method)
        elif options.command in ("ask", "agent"):
            result = assistant.answer(options.question, options.conversation, use_tools=options.command == "agent")
            print(json.dumps(result, indent=2, ensure_ascii=False)) if options.json else print_answer(result)
        elif options.command == "evaluate":
            run_evaluation(assistant, options.answers, options.agent, options.output)
        else:
            import uvicorn

            from .api import create_app

            uvicorn.run(create_app(assistant), host="127.0.0.1", port=options.port)
    except (IngestError, LLMError, NotFound, ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
