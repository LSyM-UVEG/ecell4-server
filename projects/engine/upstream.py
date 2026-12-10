"""Review a three-way upstream merge; apply only a reviewed, conflict-free candidate."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess

from source_tools import (ENGINE, SOURCE, configure_temporary_storage, download,
                          extract, load_lock, manifest, sync_tree)


def merge_trees(base, local, incoming, output, scratch):
    """Merge files using ancestor/local/upstream, including additions and deletions."""
    if output.exists():
        raise ValueError("Candidate directory already exists")
    output.mkdir(parents=True)
    scratch.mkdir(parents=True, exist_ok=True)
    trees = [manifest(p) for p in (base, local, incoming)]
    conflicts = []
    changes = []
    for relative in sorted(set().union(*trees)):
        hashes = [tree.get(relative) for tree in trees]
        before, ours, theirs = hashes
        data = None
        conflict = None
        if ours == theirs or theirs == before:
            data = (local / relative).read_bytes() if ours else None
        elif ours == before:
            data = (incoming / relative).read_bytes() if theirs else None
        elif before is None:
            data = (local / relative).read_bytes()
            conflict = "add/add"
        elif ours is None or theirs is None:
            data = ((local if ours else incoming) / relative).read_bytes()
            conflict = "modify/delete"
        else:
            contents = [(p / relative).read_bytes() for p in (local, base, incoming)]
            if any(b"\0" in content for content in contents):
                data = contents[0]
                conflict = "binary"
            else:
                paths = [scratch / name for name in ("local", "ancestor", "upstream")]
                for path, content in zip(paths, contents):
                    path.write_bytes(content)
                result = subprocess.run(["git", "merge-file", "-p", "--diff3",
                                         "-L", "LOCAL", "-L", "BASE", "-L", "UPSTREAM",
                                         *map(str, paths)], capture_output=True)
                if result.returncode < 0 or result.returncode > 127:
                    raise RuntimeError(result.stderr.decode(errors="replace"))
                data = result.stdout
                if result.returncode:
                    conflict = "content"
        if data is not None:
            target = output / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        if conflict:
            conflicts.append({"path": relative, "kind": conflict})
        if hashes[1] != hashes[2] or hashes[0] != hashes[1]:
            changes.append({"path": relative, "base": before, "local": ours, "upstream": theirs})
    return {"conflicts": conflicts, "changes": changes}


def has_markers(path):
    return path.is_file() and any(line.startswith((b"<<<<<<< ", b"||||||| ", b">>>>>>> "))
                                  for line in path.read_bytes().splitlines())


def read_review(directory):
    review = json.loads((directory / "review.json").read_text(encoding="utf-8"))
    if review["schema"] != 1:
        raise ValueError("Unsupported review format")
    return review


def write_review(directory, review):
    (directory / "review.json").write_text(json.dumps(review, indent=2) + "\n", encoding="utf-8")


def prepare(directory, spec):
    if directory.exists():
        raise ValueError("Choose a new review directory; existing work is never overwritten")
    directory.mkdir(parents=True)
    lock = load_lock()
    cache = directory / "cache"
    extract(download(lock["ecell4_base"], cache), directory / "ancestor")
    extract(download(spec, cache), directory / "upstream")
    shutil.copytree(SOURCE, directory / "local")
    report = merge_trees(directory / "ancestor", directory / "local", directory / "upstream",
                         directory / "candidate", directory / "merge-tmp")
    report.update(schema=1, previous_lock=lock, next_lock={**lock, "ecell4_base": spec},
                  original_files=manifest(SOURCE), resolutions=[])
    write_review(directory, report)
    print(f"Candidate: {directory / 'candidate'}; unresolved conflicts: {len(report['conflicts'])}")
    return report


def resolve(directory, relative):
    review = read_review(directory)
    matches = [item for item in review["conflicts"] if item["path"] == relative]
    if not matches:
        raise ValueError("This path is not an unresolved conflict")
    path = (directory / "candidate" / relative).resolve()
    if not path.is_relative_to((directory / "candidate").resolve()) or has_markers(path):
        raise ValueError("Resolve or delete the candidate file before marking it resolved")
    review["conflicts"] = [item for item in review["conflicts"] if item["path"] != relative]
    review["resolutions"].append(relative)
    write_review(directory, review)


def apply(directory, source=SOURCE, lock_path=ENGINE / "upstream.lock.json"):
    review = read_review(directory)
    if review.get("applied"):
        raise ValueError("This review has already been applied")
    if review["conflicts"]:
        raise ValueError("Unresolved conflicts; maintained sources have not been changed")
    current_lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if manifest(source) != review["original_files"] or current_lock != review["previous_lock"]:
        raise ValueError("Maintained source or lock changed since preparation; prepare a new merge")
    candidate = directory / "candidate"
    files = manifest(candidate)
    if not files or any(has_markers(candidate / name) for name in files):
        raise ValueError("Empty candidate or conflict markers remain")
    # Keep an exact rollback copy, including local edits, before the first write.
    backup = directory / "before-apply"
    shutil.copytree(source, backup)
    old_lock = lock_path.read_bytes()
    try:
        sync_tree(candidate, source)
        lock_path.write_text(json.dumps(review["next_lock"], indent=2) + "\n", encoding="utf-8")
    except Exception:
        sync_tree(backup, source)
        lock_path.write_bytes(old_lock)
        raise
    review["applied"] = True
    review["applied_files"] = files
    write_review(directory, review)


def main():
    scratch = configure_temporary_storage().resolve()
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    preview = commands.add_parser("prepare")
    preview.add_argument("directory", type=Path)
    preview.add_argument("--url", required=True, help="Immutable upstream source archive URL")
    preview.add_argument("--sha256", required=True)
    preview.add_argument("--reference", required=True, help="Exact commit or release identifier")
    for name in ("resolve", "apply"):
        command = commands.add_parser(name)
        command.add_argument("directory", type=Path)
        if name == "resolve":
            command.add_argument("path", help="Relative path from review.json")
    args = cli.parse_args()
    directory = args.directory.resolve()
    if directory == scratch or not directory.is_relative_to(scratch):
        cli.error("Review directories must be inside .build/")
    if args.command == "prepare":
        prepare(directory, {"repository": load_lock()["ecell4_base"]["repository"],
                            "url": args.url, "sha256": args.sha256, "reference": args.reference})
    elif args.command == "resolve":
        resolve(directory, args.path)
    else:
        apply(directory)
        print("Applied reviewed sources. Run builds/tests, then review and commit the SVN diff.")


if __name__ == "__main__":
    main()
