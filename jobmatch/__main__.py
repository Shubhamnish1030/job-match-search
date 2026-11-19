"""Command line: python -m jobmatch {index,search,match}"""
import argparse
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


def main(argv=None):
    parser = argparse.ArgumentParser(prog="jobmatch", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("index", help="embed all jobs and save the index")

    p = sub.add_parser("search", help="find jobs by meaning")
    p.add_argument("query")
    p.add_argument("-k", type=int, default=5)

    p = sub.add_parser("match", help="rank jobs for a resume")
    p.add_argument("resume", help="path to a plain-text resume")
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--location")
    p.add_argument("--remote-only", action="store_true")
    p.add_argument("--type", choices=["internship", "full-time"])
    p.add_argument("--min-stipend", type=int, default=0)

    args = parser.parse_args(argv)
    embedder = Embedder()

    if args.command == "index":
        index = JobIndex.build(load_jobs(), embedder)
        index.save(INDEX_PATH)
        print(f"Indexed {len(index.jobs)} jobs -> {INDEX_PATH}")
        return

    index = get_index(embedder)

    if args.command == "search":
        for job, score in index.search(embedder.embed_query(args.query), k=args.k):
            print(f"{score:.3f}  {describe(job)}")
        return

    resume = Path(args.resume).read_text(encoding="utf-8")
    prefs = Preferences(args.location, args.remote_only, args.type, args.min_stipend)
    results = match(resume, index, embedder, prefs, k=args.k)
    if not results:
        print("No jobs satisfy these preferences.")
    for r in results:
        print(f"{r['score']:.3f}  {describe(r['job'])}")
        print(f"       why: {explain(r)}")


if __name__ == "__main__":
    main()
