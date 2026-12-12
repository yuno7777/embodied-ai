"""Compatibility entry point for the native throughput benchmark."""

from embodied_ai.benchmark_native import main, trial

__all__ = ["main", "trial"]

if __name__ == "__main__":
    main()
