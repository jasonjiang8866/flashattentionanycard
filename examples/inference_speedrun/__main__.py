"""Create and independently replay synthetic v1 requests with only the standard library."""

import argparse
import json
from pathlib import Path

from .contract import PLAN_PATH, PLAN_SHA256, manifest, read_plan
from .replay import replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("plan", help="validate the exact v1 plan and all prompt splits")
    validate.add_argument("path", type=Path, nargs="?", default=PLAN_PATH)
    commands.add_parser("fixture", help="write a new CPU fixture directory").add_argument(
        "root", type=Path
    )
    commands.add_parser("boundaries", help="run synthetic decision boundary cases")
    check = commands.add_parser("replay", help="recompute all scores from raw rows")
    check.add_argument("root", type=Path)
    check.add_argument("--expect-freeze", help="independently recorded canonical freeze SHA-256")
    args = parser.parse_args()
    try:
        if args.command == "plan":
            plan = read_plan(args.path)
            splits = manifest()["splits"]
            result = {
                "protocol": plan["protocol"],
                "plan_sha256": PLAN_SHA256,
                "execution": plan["execution"],
                "synthetic_splits": len(splits),
                "unique_prompts": sum(x["count"] for x in splits.values()),
            }
        elif args.command == "boundaries":
            from .boundaries import exercise

            result = exercise()
            print(json.dumps(result, indent=2, allow_nan=False))
            return int(not result["all_expected"])
        elif args.command == "fixture":
            from .fixture import create

            result = create(args.root)
            del result["windows"]
        else:
            result = replay(args.root, args.expect_freeze)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))
    return int(args.command != "plan" and result["decision"]["status"] != "synthetic_only")


if __name__ == "__main__":
    raise SystemExit(main())
