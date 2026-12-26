"""Reproduce the second preregistered D15 arm with the shared tournament."""
from codas.core.d15_loop import run as tournament

def run(folder,reviews=None,replay=False):
    return tournament(folder,reviews,replay,balanced=True)
