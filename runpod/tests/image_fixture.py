"""Use a real, image-compatible controller revision for historical CPU scenarios."""

from unittest.mock import patch

from runpod import paid_smoke

# Last main before attention was added. Keep the real diff against the pinned
# image source. Only the fixture's HEAD lookup points at the old controller.
HISTORICAL_HEAD = "1e3f193dbfc754f5245aeba1aeb7dabf7a2961f5"


def historical_checkout():
    git = paid_smoke.git

    def historical_git(*args):
        if args == ("rev-parse", "HEAD"):
            return HISTORICAL_HEAD
        return git(*args)

    return patch.object(paid_smoke, "git", historical_git)
