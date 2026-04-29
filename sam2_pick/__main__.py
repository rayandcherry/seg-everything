"""sam2_pick CLI: local click-prompt segmentation tool."""
import argparse
import sys
from pathlib import Path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m sam2_pick",
        description="Local SAM2 click-prompt segmentation tool.",
    )
    p.add_argument("image", type=Path, help="path to input image")
    p.add_argument("--port", type=int, default=7777, help="HTTP port (default 7777)")
    p.add_argument("--output", type=Path, default=Path("./sam2_output"),
                   help="output directory for saved masks")
    p.add_argument("--model", choices=["tiny", "small", "base_plus", "large"],
                   default="base_plus", help="SAM2 model size")
    p.add_argument("--max-side", type=int, default=1024,
                   help="resize image to this max long-edge for inference")
    p.add_argument("--no-browser", action="store_true",
                   help="do not auto-open browser")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.image.exists():
        print(f"error: image not found: {args.image}", file=sys.stderr)
        return 1
    args.output.mkdir(parents=True, exist_ok=True)
    print(f"loaded args: image={args.image} port={args.port} model={args.model}")
    # TODO (next tasks): build SAM2Picker, start FastAPI server.
    return 0


if __name__ == "__main__":
    sys.exit(main())
