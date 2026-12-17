"""Build the app and SauronEye zips of a release from a git commit.

Usage:
    python .github/scripts/make_release_zips.py --version v1.1.0 [--commit HEAD] [--outdir dist]

It writes two zips:

    Taxonomic_Reprompt_app_<version>.zip    (folder TaxonomicReprompt/)
    SauronEye_vlm_framework_<version>.zip   (folder SauronEye/)

Each zip holds one top-level folder named after the zip, with the files of
the subfolder at that commit plus LICENSE, LICENSE-DATA and CITATION.cff from
the repository root. Only files tracked by git go in, read from the commit and
not from the working tree. File dates are the commit date, so the same commit
gives the same zip contents.

The workflow .github/workflows/release-zips.yml runs this script for every
published release and attaches the two zips to it.
"""
import argparse
import subprocess
import time
import zipfile
from pathlib import Path

PACKAGES = {
    "Taxonomic_Reprompt_app": "TaxonomicReprompt",
    "SauronEye_vlm_framework": "SauronEye",
}
ROOT_FILES = ["LICENSE", "LICENSE-DATA", "CITATION.cff"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", required=True, help="release tag, e.g. v1.1.0")
    parser.add_argument("--commit", default="HEAD", help="commit to read the files from")
    parser.add_argument("--outdir", default="dist", help="where to write the zips")
    parser.add_argument("--repo", default=".", help="path to the git repository")
    args = parser.parse_args()

    def git(*cmd):
        return subprocess.run(["git", "-C", args.repo, *cmd], check=True,
                              capture_output=True).stdout

    def blobs(path):
        """(mode, path) of every tracked file under path at the commit."""
        out = git("ls-tree", "-r", "-z", args.commit, "--", path).decode("utf-8")
        for record in filter(None, out.split("\0")):
            meta, name = record.split("\t", 1)
            mode, kind, _ = meta.split()
            if kind == "blob":
                yield mode, name

    # Resolve tags and branch names to the commit itself.
    args.commit = git("rev-parse", "--verify", f"{args.commit}^{{commit}}").decode().strip()
    stamp = int(git("show", "-s", "--format=%ct", args.commit).decode().strip())
    date_time = time.gmtime(stamp)[:6]
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    for stem, folder in PACKAGES.items():
        name = f"{stem}_{args.version}"
        files = [(mode, path, path[len(folder) + 1:]) for mode, path in blobs(folder)]
        if not files:
            raise SystemExit(f"{folder}/ has no tracked files at {args.commit}")
        for root_file in ROOT_FILES:
            found = [(mode, path, path) for mode, path in blobs(root_file) if path == root_file]
            if not found:
                raise SystemExit(f"{root_file} is missing at {args.commit}")
            files += found
        arcnames = [arc for _, _, arc in files]
        if len(arcnames) != len(set(arcnames)):
            raise SystemExit(f"two files share a name in {name}")

        zpath = outdir / f"{name}.zip"
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
            for mode, path, arc in sorted(files, key=lambda f: f[2]):
                info = zipfile.ZipInfo(f"{name}/{arc}", date_time=date_time)
                info.compress_type = zipfile.ZIP_DEFLATED
                perm = 0o755 if mode == "100755" else 0o644
                info.external_attr = (0o100000 | perm) << 16
                z.writestr(info, git("show", f"{args.commit}:{path}"))
        print(f"{zpath}: {len(files)} files, {zpath.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
