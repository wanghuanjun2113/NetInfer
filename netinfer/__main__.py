import argparse
import asyncio
from pathlib import Path

from .runtime import Config


def main():
    parser = argparse.ArgumentParser(description="Qwen3.8-27B W8A8 on 4 x Ascend 910B4")
    parser.add_argument("model", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8000, type=int)
    parser.add_argument("--drafts", choices=["auto", *map(str, range(7))], default="auto")
    parser.add_argument("--chunk", type=int, choices=[2048, 4096, 8192, 16384], default=Config.chunk)
    parser.add_argument("--pages", default=Config.pages, type=int)
    parser.add_argument("--eager", action="store_true")
    args = parser.parse_args()
    if args.pages < 545:
        parser.error("--pages must hold one maximum request including draft space")
    from .server import serve

    adaptive = args.drafts == "auto"
    cfg = Config(args.model, args.pages, args.chunk, 6 if adaptive else int(args.drafts), not args.eager, adaptive)
    asyncio.run(serve(cfg, args.host, args.port))


if __name__ == "__main__":
    main()
