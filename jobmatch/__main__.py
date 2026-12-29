"""Command line: python -m jobmatch {index,search,match,gaps,similar,list,skills,show,profile,serve}"""
import argparse
import difflib
import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from .data import load_jobs
from .diversify import mmr
from .embedder import Embedder
from .hybrid import FUSIONS, HybridSearch
from .index import JobIndex
from .match import Preferences, canonical_city, canonical_skill, explain, match, skill_gaps
from .profile import known_skills, parse_profile, profile_query
from .resume import read_resume
from .server import JobAPI, make_server

INDEX_PATH = Path("jobs_index.npz")


def get_index(embedder):
    """The saved index if it is still good, otherwise a freshly built one (which is then saved)."""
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
    """One line for a job: id, title, company, then place, type and pay in brackets."""
    place = job["location"] + (" / remote ok" if job["remote"] and job["location"] != "Remote" else "")
    return f"{job['id']}  {job['title']} @ {job['company']}  [{place}, {job['type']}, INR {job['stipend']:,}/mo]"


def show_job(job_id, as_json=False):
    """Print one posting in full. Needs no embedding model."""
    by_id = {job["id"]: job for job in load_jobs()}
    job = by_id.get(job_id.strip().upper())
    if job is None:
        sys.exit(f"No job has the id {job_id!r}. Ids look like {min(by_id)} and go up to {max(by_id)}.")
    if as_json:
        print_json(job)
        return
    print(describe(job))
    print(f"Skills: {', '.join(job['skills'])}")
    print(job["description"])


def read_resume_or_exit(path):
    """The resume text, or exit with one line that says why it could not be read."""
    try:
        return read_resume(path)
    except (OSError, ValueError) as e:
        sys.exit(f"Could not read the resume: {e}")


def show_profile(path, as_json=False):
    """Print what the text rules read out of a resume. Needs no embedding model."""
    profile = parse_profile(read_resume_or_exit(path), load_jobs())
    if as_json:
        print_json(asdict(profile))
        return
    print(f"Skills ({len(profile.skills)}): {', '.join(profile.skills) or 'none found'}")
    print(f"Experience: {'not stated' if profile.years is None else f'{profile.years:g} years'}")
    print(f"Interests: {', '.join(profile.interests) or 'none stated'}")


def unknown_location_note(location, jobs):
    """A hint for a --location that no posting is in (a typo, or a city with no jobs), else None."""
    cities = sorted({job["location"] for job in jobs if job["location"] != "Remote"})
    if canonical_city(location) in [city.lower() for city in cities] + ["remote"]:
        return None
    return (f"Note: no posting is in {location!r}, so only remote jobs can fit. "
            f"Cities in the data: {', '.join(cities)}.")


def unknown_skill_note(skill, jobs):
    """A hint for a --skill that no posting lists, with the nearest skill names if any, else None."""
    listed = known_skills(jobs)
    if canonical_skill(skill) in listed:
        return None
    close = difflib.get_close_matches(canonical_skill(skill), listed, n=3, cutoff=0.7)
    hint = f" Did you mean: {', '.join(close)}?" if close else " `python -m jobmatch skills` lists the ones they do."
    return f"Note: no posting lists the skill {skill!r}, so nothing can match.{hint}"


def nothing_found(args):
    """The line shown in place of an empty result list."""
    if getattr(args, "min_score", None) is not None:
        return f"No jobs score {args.min_score:g} or higher with these preferences."
    return "No jobs satisfy these preferences."


def print_gaps(gaps, n_matches, args):
    """Print the missing skills counted over the best matches, as lines or as JSON."""
    if args.json:
        print_json(gaps)
        return
    if not n_matches:
        print(nothing_found(args))
        return
    if not gaps:
        print(f"Your resume shows every skill your top {n_matches} matches list.")
        return
    print(f"Skills your top {n_matches} matches list that were not found in your resume:")
    for gap in gaps:
        print(f"  {gap['skill']:<20} {gap['count']} of {n_matches}  ({', '.join(gap['jobs'])})")


def print_json(results):
    """Print as indented JSON, keeping non-English letters readable."""
    print(json.dumps(results, indent=2, ensure_ascii=False))


def positive_int(text):
    """argparse type for -k: a whole number, 1 or more."""
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be a whole number, 1 or more (got {text!r})")
    return value


def unit_fraction(text):
    """argparse type for --diversity: a number from 0 to 1."""
    try:
        value = float(text)
    except ValueError:
        value = -1.0
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError(f"must be a number from 0 to 1 (got {text!r})")
    return value


def diversity_pool(k):
    """How many of the most relevant jobs --diversity may choose from when k are shown.

    Choosing from every job lets ones with little to do with the query in, only
    because they resemble nothing else. Four times k, and at least ten, keeps
    the choice among jobs that are relevant to begin with.
    """
    return max(4 * k, 10)


def add_diversity_option(p):
    p.add_argument("--diversity", type=unit_fraction, default=0.0, metavar="AMOUNT",
                   help="from 0 to 1: how strongly to avoid showing postings that resemble one another "
                        "(default 0, off). Results are then listed in the order picked, not by score")


def add_filter_options(p):
    """The preference filters, shared by every command that lists jobs."""
    p.add_argument("--location", help="city you will work from (remote jobs always fit)")
    p.add_argument("--remote-only", action="store_true", help="only jobs that can be done remotely")
    p.add_argument("--type", choices=["internship", "full-time"])
    p.add_argument("--min-stipend", type=int, default=0, help="lowest pay to show, INR per month")
    p.add_argument("--skill", action="append", default=[], metavar="SKILL",
                   help="only jobs that list this skill; repeat it to require several")


def preferences_from(args, jobs):
    """The Preferences the filter options ask for. Prints a note for a city or skill that no posting has."""
    notes = [unknown_location_note(args.location, jobs)] if args.location else []
    notes += [unknown_skill_note(skill, jobs) for skill in args.skill]
    for note in notes:
        if note:
            print(note, file=sys.stderr)  # stderr, so --json output stays valid JSON
    return Preferences(args.location, args.remote_only, args.type, args.min_stipend, tuple(args.skill))


def list_jobs(args):
    """Print every posting that fits the filters, in file order unless --sort says otherwise. Needs no embedding model."""
    jobs = load_jobs()
    prefs = preferences_from(args, jobs)
    fitting = [job for job in jobs if prefs.allows(job)]
    if args.sort == "stipend":
        fitting.sort(key=lambda job: -job["stipend"])  # highest pay first; equal pay stays in file order
    elif args.sort == "company":
        fitting.sort(key=lambda job: job["company"].lower())
    if args.json:
        print_json(fitting)
        return
    if not fitting:
        print(nothing_found(args))
    for job in fitting:
        print(describe(job))


def skill_counts(jobs):
    """(skill, number of postings that list it), most listed first, then by name."""
    counts = Counter(skill.lower() for job in jobs for skill in job["skills"])
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))


def list_skills(args):
    """Print how many of the postings that fit the filters list each skill. Needs no embedding model."""
    jobs = load_jobs()
    prefs = preferences_from(args, jobs)
    fitting = [job for job in jobs if prefs.allows(job)]
    counts = skill_counts(fitting)
    if args.json:
        print_json([{"skill": skill, "postings": n} for skill, n in counts])
        return
    if not fitting:
        print(nothing_found(args))
        return
    print(f"{len(counts)} skills across {len(fitting)} postings:")
    for skill, n in counts:
        print(f"  {n:>3}  {skill}")


def port_number(text):
    """argparse type for --port: 0 (any free port) to 65535."""
    try:
        value = int(text)
    except ValueError:
        value = -1
    if not 0 <= value <= 65535:
        raise argparse.ArgumentTypeError(f"must be a port number from 0 to 65535 (got {text!r})")
    return value


def serve(index, embedder, host, port):
    """Run the JSON API until Ctrl+C."""
    try:
        server = make_server(JobAPI(index, embedder), host, port)
    except OSError as e:  # the port is taken, or the host is not an address of this machine
        sys.exit(f"Could not start the server on {host}:{port}: {e}")
    bound_host, bound_port = server.server_address[:2]
    if bound_host not in ("127.0.0.1", "::1", "localhost"):
        print(f"Note: listening on {bound_host}, so other machines on the network can reach this server. "
              "It has no login.", file=sys.stderr)
    print(f"Serving {len(index.jobs)} jobs on http://{bound_host}:{bound_port}  (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        server.server_close()


def add_result_options(p):
    """The filters and output options shared by `search`, `match` and `gaps`."""
    p.add_argument("-k", type=positive_int, default=5, help="how many results to show (default 5)")
    add_filter_options(p)
    p.add_argument("--min-score", type=float, default=None, metavar="SCORE",
                   help="hide results that score below this (scores run from about 0 to 1)")
    p.add_argument("--json", action="store_true", help="print the results as a JSON list")


def main(argv=None):
    """Run the command line. `argv` is a list of arguments; None means use sys.argv."""
    parser = argparse.ArgumentParser(prog="jobmatch", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("index", help="embed all jobs and save the index")

    p = sub.add_parser("search", help="find jobs by meaning")
    p.add_argument("query")
    p.add_argument("--hybrid", action="store_true",
                   help="mix in keyword (BM25) matches; scores then run from 0 to 1 within this query")
    p.add_argument("--fusion", choices=FUSIONS, default=None,
                   help="how --hybrid joins the two rankings: weighted scores (default) or reciprocal rank fusion")
    add_diversity_option(p)
    add_result_options(p)

    p = sub.add_parser("match", help="rank jobs for a resume")
    p.add_argument("resume", help="path to a resume: plain text or a PDF")
    p.add_argument("--from-profile", action="store_true",
                   help="compare jobs with the interests and skills read from the resume, not with its whole text")
    add_result_options(p)

    p = sub.add_parser("similar", help="find the postings most like a given one")
    p.add_argument("job_id", help="the id of the posting to start from, for example J05")
    add_diversity_option(p)
    add_result_options(p)

    p = sub.add_parser("gaps", help="list the skills a resume lacks for its best matches")
    p.add_argument("resume", help="path to a resume: plain text or a PDF")
    add_result_options(p)

    p = sub.add_parser("list", help="list the postings that fit the filters, without ranking them")
    add_filter_options(p)
    p.add_argument("--sort", choices=["id", "stipend", "company"], default="id",
                   help="order of the list: by id (default), highest stipend first, or company name")
    p.add_argument("--json", action="store_true", help="print the postings as a JSON list")

    p = sub.add_parser("skills", help="count how many postings list each skill")
    add_filter_options(p)
    p.add_argument("--json", action="store_true", help="print the counts as a JSON list")

    p = sub.add_parser("show", help="print one posting in full")
    p.add_argument("job_id", help="the id printed in front of each result, for example J05")
    p.add_argument("--json", action="store_true", help="print the posting as JSON")

    p = sub.add_parser("profile", help="print the skills, experience and interests read from a resume")
    p.add_argument("resume", help="path to a resume: plain text or a PDF")
    p.add_argument("--json", action="store_true", help="print the profile as JSON")

    p = sub.add_parser("serve", help="run a JSON API over the postings (GET / lists the endpoints)")
    p.add_argument("--host", default="127.0.0.1", help="address to listen on (default 127.0.0.1: this machine only)")
    p.add_argument("--port", type=port_number, default=8000, help="port to listen on (default 8000; 0 picks a free one)")

    args = parser.parse_args(argv)
    if args.command == "show":
        show_job(args.job_id, args.json)
        return
    if args.command == "list":
        list_jobs(args)
        return
    if args.command == "skills":
        list_skills(args)
        return
    if args.command == "profile":
        show_profile(args.resume, args.json)
        return
    if args.command == "search" and not args.query.strip():
        sys.exit("The search query is empty. Describe the job you are looking for.")
    if args.command == "search" and args.fusion and not args.hybrid:
        sys.exit("--fusion only applies to hybrid search. Add --hybrid.")
    resume = None
    if args.command in ("match", "gaps"):
        resume = read_resume_or_exit(args.resume)  # before the model loads, so a bad path fails fast
    embedder = Embedder()

    if args.command == "index":
        index = JobIndex.build(load_jobs(), embedder)
        index.save(INDEX_PATH)
        print(f"Indexed {len(index.jobs)} jobs -> {INDEX_PATH}")
        return

    index = get_index(embedder)
    if args.command == "serve":
        serve(index, embedder, args.host, args.port)
        return
    prefs = preferences_from(args, index.jobs)

    if args.command in ("search", "similar"):
        allowed = {job["id"] for job in index.jobs if prefs.allows(job)}
        # diversifying picks k out of a larger pool of the most relevant jobs
        pool = diversity_pool(args.k) if args.diversity else args.k
        if args.command == "similar":
            try:
                results = index.similar(args.job_id.strip().upper(), k=pool, allowed=allowed)
            except KeyError:
                sys.exit(f"No job has the id {args.job_id!r}.")
        elif args.hybrid:
            query_vector = embedder.embed_query(args.query)
            hybrid = HybridSearch(index, fusion=args.fusion or "weighted")
            results = hybrid.search(args.query, query_vector, k=pool, allowed=allowed)
        else:
            results = index.search(embedder.embed_query(args.query), k=pool, allowed=allowed)
        if args.min_score is not None:
            results = [(job, score) for job, score in results if score >= args.min_score]
        if args.diversity:
            results = mmr(results, index, k=args.k, diversity=args.diversity)
        if args.json:
            print_json([{"score": round(score, 4), "job": job} for job, score in results])
            return
        if not results:
            print(nothing_found(args))
        for job, score in results:
            print(f"{score:.3f}  {describe(job)}")
        return

    query_text = None
    if args.command == "match" and args.from_profile:
        query_text = profile_query(parse_profile(resume, index.jobs))
        if not query_text:
            print("Note: no interests or known skills were found in the resume, so its whole text is used.",
                  file=sys.stderr)
    results = match(resume, index, embedder, prefs, k=args.k, query_text=query_text)
    if args.min_score is not None:
        results = [r for r in results if r["score"] >= args.min_score]
    if args.command == "gaps":
        print_gaps(skill_gaps(results), len(results), args)
        return
    if args.json:
        print_json([{**r, "why": explain(r)} for r in results])
        return
    if not results:
        print(nothing_found(args))
    for r in results:
        print(f"{r['score']:.3f}  {describe(r['job'])}")
        print(f"       why: {explain(r)}")


if __name__ == "__main__":
    main()
