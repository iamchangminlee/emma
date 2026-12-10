"""EMMA's public commands and optional paper workflows."""

import argparse
import importlib
import sys

from . import __version__


COMMANDS = {
    "render-front": "render a source portrait and save its camera",
    "stylize-front": "edit the portrait with GPT Image 2 (optional, paid API)",
    "edit": "save a stylized GaussianAvatar and a three-view MP4",
    "render-video": "render an MP4 from a previously exported avatar",
    "doctor": "check the installation and GPU",
}
RESEARCH = {
    "train-source": "train a source avatar from a prepared scene",
    "export": "export a completed run again",
    "prepare": "register inputs for a paper case",
    "preflight": "verify inputs, dependencies and GPU",
    "preprocess": "fit a textured head to the frontal image",
    "run": "run or resume a complete paper case",
    "batch": "run a list of cases on one GPU",
    "ablation": "run a paper ablation",
    "evaluate": "compute paper metrics",
    "paper224": "run or summarize the 224-case evaluation",
    "inspect": "verify and summarize a completed run",
    "visualize": "compare renders and metrics",
}


def main(argv=None):
    args = sys.argv[1:] if argv is None else list(argv)
    if args and args[0] == "viewer":
        args[0] = "render-video"
    if args and args[0] == "demo":
        print("The 306 checkpoint is pending permission. Build the avatar in docs/input-avatar.md, "
              "then follow README steps 3A and 4.", file=sys.stderr)
        return 2
    if args and (args[0] in COMMANDS or args[0] in RESEARCH):
        module = importlib.import_module("emma.commands." + args[0].replace("-", "_"))
        return module.main(args[1:])

    parser = argparse.ArgumentParser(
        prog="emma", description="Stylize a GaussianAvatar with a frontal image.",
        epilog="Start with python emma.py render-front --help or python emma.py edit --help.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--help-all", action="help", help="include paper and evaluation commands")
    commands = parser.add_subparsers(title="commands", metavar="COMMAND")
    for name, help_text in (COMMANDS | RESEARCH if "--help-all" in args else COMMANDS).items():
        commands.add_parser(name, help=help_text)
    parser.parse_args(args)
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
