"""Subprocess entrypoint; numerical behavior lives in runner and the selected adapter."""

import argparse

from .runner import _worker

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job")
    parser.add_argument("--recover", action="store_true")
    parser.add_argument("--job-sha256", required=True)
    args = parser.parse_args()
    _worker(args.job, recover=args.recover, expected_job_sha256=args.job_sha256)
