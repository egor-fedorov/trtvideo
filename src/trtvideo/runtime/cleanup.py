"""Release an owned resource without replacing an earlier processing failure."""

from collections.abc import Callable, Generator
from contextlib import contextmanager


@contextmanager
def release_after(release: Callable[[], object]) -> Generator[None, None, None]:
    try:
        yield
    except BaseException as error:
        try:
            release()
        except Exception as cleanup_error:
            error.add_note(f"Cleanup also failed: {cleanup_error}")
            for note in getattr(cleanup_error, "__notes__", ()):
                error.add_note(note)
        raise
    else:
        release()
