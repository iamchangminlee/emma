"""Commands for preparing, stylizing, and rendering Gaussian head avatars."""

import argparse
import importlib
import sys

from . import __version__

COMMANDS = {
    "train-source": "train a source avatar from a prepared scene",
    "render-front": "render a source portrait and save its camera",
    "stylize-front": "edit the portrait with GPT Image 2 (optional, paid API)",
    "edit": "save a stylized GaussianAvatar and a three-view MP4",
    "render-video": "render an MP4 from a previously exported avatar",
    "doctor": "check the installation and GPU",
}


def main(argv=None):
    args = sys.argv[1:] if argv is None else list(argv)
    if args and args[0] in COMMANDS:
        command = args[0].replace("-", "_")
        if command in {"render_front", "render_video"}:
            from emma.commands import render

            return getattr(render, command)(args[1:])
        module = importlib.import_module("emma.commands." + command)
        return module.main(args[1:])

    parser = argparse.ArgumentParser(
        prog="emma", description="Stylize a GaussianAvatar with a frontal image.",
        epilog="Start with python emma.py render-front --help or python emma.py edit --help.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(title="commands", metavar="COMMAND")
    for name, help_text in COMMANDS.items():
        commands.add_parser(name, help=help_text)
    parser.parse_args(args)
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
