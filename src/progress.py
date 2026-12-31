"""Short-lived progress display for photo processing."""

from contextlib import contextmanager
from math import ceil
from time import perf_counter

import streamlit as st


@contextmanager
def photo_progress(label, total):
    bar = st.progress(0, text=f"{label} · 0 of {total:,} · Estimating time…")
    start = last = perf_counter()
    first = None

    def update(done, count):
        nonlocal last, first
        now = perf_counter()
        if first is None:
            first = (done, now)
        elif now - last < 0.25 and done < count:
            return
        last = now
        text = f"{label} · {done:,} of {count:,}"
        if done < count:
            # Drop startup overhead once a second batch is available.
            base, since = first if done > first[0] else (0, start)
            seconds = max(1, ceil((now - since) * (count - done) / (done - base)))
            minutes, seconds = divmod(seconds, 60)
            duration = f"{minutes}m {seconds}s" if minutes else f"{seconds}s"
            text += f" · About {duration} left"
        bar.progress(done / count, text=text)

    try:
        yield update
    finally:
        bar.empty()
