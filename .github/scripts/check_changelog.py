"""Fail a pull request that changes crimm/ without a changelog fragment (#187).

Run by .github/workflows/changelog.yml:

    python .github/scripts/check_changelog.py <base-sha> <head-sha>

with the pull request's labels as a JSON list in the environment variable PR_LABELS.
The decision itself is `check`, which the tests call directly.
"""

import json
import os
import subprocess
import sys

PACKAGE = "crimm/"
FRAGMENTS = "changelog.d/"
SKIP_LABEL = "no-changelog"


def is_fragment(path):
    return path.startswith(FRAGMENTS) and path != FRAGMENTS + "README.md"


def check(changes, labels):
    """Return (ok, message) for a pull request.

    changes: (status, path) pairs from `git diff --name-status --no-renames`, status
        one of A, M, D, T.
    labels: names of the labels on the pull request.
    """
    package = sorted(path for _, path in changes if path.startswith(PACKAGE))
    if not package:
        return True, "No file under crimm/ changed; no changelog fragment needed."
    fragments = sorted(
        path for status, path in changes if status != "D" and is_fragment(path)
    )
    if fragments:
        return True, "Changelog fragment: " + ", ".join(fragments)
    if SKIP_LABEL in labels:
        return True, f"Label '{SKIP_LABEL}': changes to crimm/ need no fragment."
    shown = ", ".join(package[:5]) + (" ..." if len(package) > 5 else "")
    return False, (
        f"This pull request changes {shown} but adds no changelog fragment.\n"
        "Add one to changelog.d/ (naming: changelog.d/README.md), or, if users will not "
        f"notice the change, add the label '{SKIP_LABEL}'."
    )


def changed_files(base, head):
    out = subprocess.run(
        ["git", "diff", "-z", "--name-status", "--no-renames", f"{base}...{head}"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    # -z: "<status>\0<path>\0" pairs, paths unquoted
    fields = out.split("\0")[:-1]
    return [(status[0], path) for status, path in zip(fields[::2], fields[1::2])]


def main(argv):
    base, head = argv[1], argv[2]
    labels = json.loads(os.environ.get("PR_LABELS") or "[]")
    ok, message = check(changed_files(base, head), labels)
    print(message)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
