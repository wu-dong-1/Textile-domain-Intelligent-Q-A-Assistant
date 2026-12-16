import argparse
from pathlib import Path

from .engine import AnswerEngine
from .knowledge import KnowledgeStore
from .model_clients import OpenAICompatibleClient
from .settings import Settings


def main() -> None:
    parser = argparse.ArgumentParser(description="纺织领域问答原型")
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("ingest", help="导入 UTF-8 文本文件")
    ingest.add_argument("path", type=Path)
    ask = commands.add_parser("ask", help="在知识库中提问")
    ask.add_argument("question")
    commands.add_parser("serve", help="启动本地网页")
    args = parser.parse_args()

    settings = Settings.from_environment()
    store = KnowledgeStore(settings.database_path)
    engine = AnswerEngine(store, settings, OpenAICompatibleClient(settings))
    try:
        if args.command == "ingest":
            paths = sorted(args.path.glob("*.txt")) if args.path.is_dir() else [args.path]
            for path in paths:
                count = engine.ingest(path.stem, str(path), path.read_text(encoding="utf-8"))
                print(f"已导入 {path}，知识片段 {count} 个")
        elif args.command == "ask":
            result = engine.answer(args.question)
            print(result.answer)
            print(f"\n检索：{result.retrieval_mode}，生成：{result.generation_mode}")
            for index, source in enumerate(result.sources, 1):
                print(f"[{index}] {source.title} | {source.source} | score={source.score:.4f}")
        else:
            import uvicorn

            uvicorn.run("textile_qa.api:app", host="127.0.0.1", port=8000, reload=False)
    finally:
        store.close()


if __name__ == "__main__":
    main()
