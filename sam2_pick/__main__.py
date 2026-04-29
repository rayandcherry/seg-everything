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
    import uvicorn
    from sam2_pick.inference import SAM2Picker
    from sam2_pick.server import create_app

    args = parse_args(argv)
    if not args.image.exists():
        print(f"error: image not found: {args.image}", file=sys.stderr)
        return 1
    args.output.mkdir(parents=True, exist_ok=True)

    print(f"loading SAM2 ({args.model})...", flush=True)
    picker = SAM2Picker(model_size=args.model)
    print(f"computing image embedding for {args.image}...", flush=True)
    picker.load_image(args.image, max_side=args.max_side)

    image_basename = args.image.stem
    app = create_app(picker, args.output, image_basename)

    port = _find_free_port(args.port)
    if port != args.port:
        print(f"port {args.port} busy, using {port}", file=sys.stderr)
    print(f"sam2_pick running at http://localhost:{port}", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
    return 0


def _find_free_port(start: int, limit: int = 32) -> int:
    import socket
    for offset in range(limit):
        port = start + offset
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError(f"no free port found in [{start}, {start + limit})")


if __name__ == "__main__":
    sys.exit(main())
