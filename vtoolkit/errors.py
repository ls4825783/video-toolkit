"""User-facing errors. CLIs print these and exit non-zero."""


class ToolError(Exception):
    """A problem the user can fix. The message is the whole explanation."""
