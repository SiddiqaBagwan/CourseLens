"""Interactive and one-shot CLI for CourseLens."""

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import TypedDict

from dotenv import load_dotenv

from courselens.generation.answer import GroundedAnswer, generate_grounded_answer


class CourseConfig(TypedDict):
    """Configuration for an indexed CourseLens course."""

    label: str
    persist_directory: str
    collection_name: str


COURSES: dict[str, CourseConfig] = {
    "ds": {
        "label": "Data Structures (DS_Course_Notes.pdf)",
        "persist_directory": "data/chroma",
        "collection_name": "courselens",
    },
    "oop": {
        "label": "Object-Oriented Programming (OOP Main Content_Course Notes.pdf)",
        "persist_directory": "data/chroma_oop",
        "collection_name": "oop_notes",
    },
}


def load_project_env(env_path: str | Path = ".env") -> bool:
    """Load environment variables from the project-root ``.env`` file."""
    path = Path(env_path)
    if path.exists():
        return load_dotenv(dotenv_path=path, override=False)
    return load_dotenv(override=False)


def ask_course(
    course_key: str,
    query: str,
    top_k: int = 5,
    candidate_k: int = 20,
) -> GroundedAnswer:
    """Run grounded retrieval + generation for a selected course key."""
    key = course_key.strip().lower()
    if key not in COURSES:
        available = ", ".join(sorted(COURSES))
        raise ValueError(f"Unknown course '{course_key}'. Choose from: {available}")

    cfg = COURSES[key]
    return generate_grounded_answer(
        query=query,
        top_k=top_k,
        candidate_k=candidate_k,
        persist_directory=cfg["persist_directory"],
        collection_name=cfg["collection_name"],
    )


def _format_answer_output(result: GroundedAnswer) -> str:
    lines = [result["answer"], "", f"Verified: {result['verified']}"]
    if result["citations"]:
        lines.append("Citations:")
        for cit in result["citations"]:
            sec = cit["section_id"] or "N/A"
            pages = (
                f"p. {cit['start_page']}"
                if cit["start_page"] == cit["end_page"]
                else f"pp. {cit['start_page']}\u2013{cit['end_page']}"
            )
            lines.append(
                f"  - {cit['label']} {cit['source']} | sec {sec} | {pages} | chunk {cit['chunk_id']}"
            )
    if result["invalid_citations"]:
        lines.append(f"Invalid citations: {', '.join(result['invalid_citations'])}")
    if not result["verified"] and result["evidence_check"]["reasons"]:
        lines.append(f"Evidence notes: {'; '.join(result['evidence_check']['reasons'])}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for CourseLens."""
    load_project_env()

    parser = argparse.ArgumentParser(
        description="Ask CourseLens a question grounded in an indexed course PDF."
    )
    parser.add_argument(
        "--course",
        choices=sorted(COURSES),
        help="Course to query (ds or oop).",
    )
    parser.add_argument("--query", type=str, help="Question to ask.")
    parser.add_argument("--top-k", type=int, default=5, help="Top chunks for context.")
    parser.add_argument(
        "--candidate-k",
        type=int,
        default=20,
        help="Hybrid candidates before reranking.",
    )
    args = parser.parse_args(argv)

    course = args.course
    if not course:
        print("Available courses:")
        for key, cfg in COURSES.items():
            print(f"  [{key}] {cfg['label']}")
        course = input("Select course (ds/oop): ").strip().lower()
        if course not in COURSES:
            print(f"Invalid course '{course}'.")
            return 1

    if args.query:
        result = ask_course(
            course,
            args.query,
            top_k=args.top_k,
            candidate_k=args.candidate_k,
        )
        print(_format_answer_output(result))
        return 0

    print(f"Interactive mode for [{course}] {COURSES[course]['label']}. Type 'exit' to quit.")
    while True:
        try:
            question = input("\nQuestion: ").strip()
        except EOFError:
            break
        if not question or question.lower() in {"exit", "quit", "q"}:
            break
        result = ask_course(
            course,
            question,
            top_k=args.top_k,
            candidate_k=args.candidate_k,
        )
        print("\n" + _format_answer_output(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
