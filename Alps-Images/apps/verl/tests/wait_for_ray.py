#!/usr/bin/env python3
"""Wait for live Ray nodes without depending on autoscaler CLI output."""

import argparse
import time

import ray


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--address", required=True)
    parser.add_argument("--nodes", type=int, required=True)
    parser.add_argument("--timeout", type=float, default=300)
    args = parser.parse_args()
    if args.nodes < 1 or args.timeout <= 0:
        parser.error("--nodes and --timeout must be positive")

    ray.init(address=args.address)
    try:
        deadline = time.monotonic() + args.timeout
        while True:
            alive = sum(bool(node.get("Alive")) for node in ray.nodes())
            print(f"Ray cluster readiness: alive_nodes={alive} expected_nodes={args.nodes}", flush=True)
            if alive >= args.nodes:
                return
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Ray cluster did not reach {args.nodes} live nodes; found {alive}"
                )
            time.sleep(2)
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
