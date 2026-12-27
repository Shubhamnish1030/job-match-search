"""Command line: python -m jobmatch {index,search,match}"""
import argparse
import json
from pathlib import Path

from .data import load_jobs
from .embedder import Embedder
from .index import JobIndex
from .match import Preferences, explain, match

INDEX_PATH = Path("jobs_index.npz")


def get_index(embedder):
    jobs = load_jobs()
    if INDEX_PATH.exists():
        try:
            return JobIndex.load(INDEX_PATH, jobs)
        except ValueError:
            pass  # jobs.json changed: fall through and rebuild
    index = JobIndex.build(jobs, embedder)
    index.save(INDEX_PATH)
    return index


def describe(job):
    place = job["location"] + (" / remote ok" if job["remote"] and job["location"] != "Remote" else "")
    return f"{job['id']}  {job['title']} @ {job['company']}  [{place}, {job['type']}, INR {job['stipend']:,}/mo]"


def print_json(results):
    print(json.dumps(results, indent=2, ensure_ascii=False))


def add_result_options(p):
    """The filters and output options shared by `search` and `match`."""
    p.add_argument("--location", help="city you will work from (remote jobs always fit)")
    p.add_argument("--remote-only", action="store_true", help="only jobs that can be done remotely")
    p.add_argument("--type", choices=["internship", "full-time"])
    p.add_argument("--min-stipend", type=int, default=0, help="lowest pay to show, INR per month")
    p.add_argument("--json", action="store_true", help="print the results as a JSON list")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="jobmatch", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("index", help="embed all jobs and save the index")

    p = sub.add_parser("search", help="find jobs by meaning")
    p.add_argument("query")
    p.add_argument("-k", type=int, default=5)
    add_result_options(p)

    p = sub.add_parser("match", help="rank jobs for a resume")
    p.add_argument("resume", help="path to a plain-text resume")
    p.add_argument("-k", type=int, default=5)
    add_result_options(p)

    args = parser.parse_args(argv)
    embedder = Embedder()

    if args.command == "index":
        index = JobIndex.build(load_jobs(), embedder)
        index.save(INDEX_PATH)
        print(f"Indexed {len(index.jobs)} jobs -> {INDEX_PATH}")
        return

    index = get_index(embedder)
    prefs = Preferences(args.location, args.remote_only, args.type, args.min_stipend)

    if args.command == "search":
        allowed = {job["id"] for job in index.jobs if prefs.allows(job)}
        results = index.search(embedder.embed_query(args.query), k=args.k, allowed=allowed)
        if args.json:
            print_json([{"score": round(score, 4), "job": job} for job, score in results])
            return
        if not results:
            print("No jobs satisfy these preferences.")
        for job, score in results:
            print(f"{score:.3f}  {describe(job)}")
        return

    resume = Path(args.resume).read_text(encoding="utf-8")
    results = match(resume, index, embedder, prefs, k=args.k)
    if args.json:
        print_json([{**r, "why": explain(r)} for r in results])
        return
    if not results:
        print("No jobs satisfy these preferences.")
    for r in results:
        print(f"{r['score']:.3f}  {describe(r['job'])}")
        print(f"       why: {explain(r)}")


if __name__ == "__main__":
    main()
