"""The repository holds no robot identifiers: it is meant to be public."""

import hashlib
import os
import re
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "build", "dist"}
MESHES = ROOT / "solarian_agibot_a3" / "assets" / "meshes"

# The patterns are spelled so that this file does not match them.
OCTET = r"(?:25[0-5]|2[0-4]\d|1?\d?\d)"
PRIVATE_IP = re.compile(
    r"(?<![\d.])(?:10|192\.168|172\.(?:1[6-9]|2\d|3[01]))(?:\." + OCTET + r"){1,3}(?![\d.])"
)
ALLOWED_IPS = {"127.0.0.1"}
MAC = re.compile(r"(?i)(?<![\w:-])(?:[0-9a-f]{2}[:-]){5}[0-9a-f]{2}(?![\w:-])")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[A-Za-z]{2,}\b")
ALLOWED_EMAILS = {"noreply" + "@anthropic.com"} | {
    author["email"] for author in tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["authors"]
}
# Serial numbers and passwords never appear here, not even their format or a
# part of them: set them, comma-separated, in this variable locally to have
# the scan look for them too.
EXTRA_SECRETS = [s for s in os.environ.get("SOLARIAN_HYGIENE_SECRETS", "").split(",") if s]
SECRET = re.compile(r"(?i)(?:password|token|secret)\w*['\"]?\s*[=:]\s*(['\"])[^'\"\s]+\1")
# Lines in the git history that match on purpose, by the sha256 of the
# line, with the reason: the test warns about them instead of failing. Lines
# this file still holds are its examples, not listed.
KNOWN_IN_HISTORY = {}
# Hashes of such lines that only a local history holds, comma-separated.
KNOWN_IN_HISTORY |= {
    h.strip(): "listed in SOLARIAN_HYGIENE_KNOWN"
    for h in os.environ.get("SOLARIAN_HYGIENE_KNOWN", "").split(",")
    if h.strip()
}
# Commit messages may carry contributors' addresses in these trailers, and
# GitHub's private addresses anywhere.
TRAILER = re.compile(r"(?i)\s*(?:signed-off-by|co-authored-by):")
NOREPLY = "@users.noreply.github.com"


def repo_text_files():
    for path in sorted(ROOT.rglob("*")):
        rel = path.relative_to(ROOT)
        if not path.is_file() or path == Path(__file__).resolve():
            continue
        if any(part in SKIP_DIRS or part.startswith(".venv") or part.endswith(".egg-info") for part in rel.parts):
            continue
        if MESHES in path.parents:
            continue
        data = path.read_bytes()
        if b"\0" in data:
            continue
        try:
            yield rel, data.decode("utf-8")
        except UnicodeDecodeError:
            continue


def history_lines():
    """(where, line) for every line a commit added, and every commit message line."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, check=True).stdout.decode(
            "utf-8", "replace"
        )

    for number, line in enumerate(git("log", "--all", "--format=%B").splitlines(), 1):
        yield f"commit messages:{number}", line
    path, in_header = None, False
    # Binary files show as "Binary files ... differ", so their bytes are not read.
    for line in git("log", "-p", "--all", "--format=", "--no-color", "--no-ext-diff").splitlines():
        if line.startswith("diff --git "):
            path, in_header = None, True
        elif in_header:
            if line.startswith("+++ b/"):
                path = line[6:]
            in_header = not line.startswith("@@")
        elif line.startswith("+") and path is not None:
            yield f"history of {path}", line[1:]


def full_ips(text):
    # A private IP is four octets; shorter matches are version numbers.
    return [m for m in PRIVATE_IP.findall(text) if m.count(".") == 3 and m not in ALLOWED_IPS]


def line_problems(line, commit_message=False):
    problems = []
    emails = EMAIL.findall(line)
    if commit_message:
        emails = [] if TRAILER.match(line) else [e for e in emails if not e.lower().endswith(NOREPLY)]
    if full_ips(line):
        problems.append(f"private IP {full_ips(line)}")
    if MAC.search(line):
        problems.append("MAC address")
    if any(email not in ALLOWED_EMAILS for email in emails):
        problems.append("email address")
    if any(secret in line for secret in EXTRA_SECRETS):
        problems.append("robot secret")
    if SECRET.search(line):
        problems.append("secret value")
    return problems


def test_patterns_catch_what_they_guard_against():
    assert full_ips("at 192.168." + "1.20") == ["192.168.1.20"]
    assert full_ips("at 10.1." + "2.3") == ["10.1.2.3"]
    assert full_ips("172.20." + "0.1 and 10.101." + "3.4") == ["172.20.0.1", "10.101.3.4"]
    assert full_ips("127.0.0.1 and 10.1.2") == []
    assert MAC.search("ether " + "0a:1b:2c:" + "3d:4e:5f")
    assert MAC.search("ether " + "0A-1B-2C-" + "3D-4E-5F")
    assert not MAC.search("at 12:30:00 and sha 0a1b2c3d4e5f")
    assert line_problems("mail " + "someone" + "@example.org") == ["email address"]
    assert line_problems("Co-Authored-By: Claude <" + "noreply" + "@anthropic.com>") == []
    assert line_problems("solarian-agibot @ git+https://github.com/solarian-dev/solarian-agibot@main") == []
    trailer = "Signed-off-by: A <" + "a" + "@example.org>"
    assert line_problems(trailer) == ["email address"]
    assert line_problems(trailer, commit_message=True) == []
    assert line_problems("co-authored-by: A <" + "a" + "@example.org>", commit_message=True) == []
    assert line_problems("Reviewed-by: A <" + "a" + "@example.org>", commit_message=True) == ["email address"]
    assert line_problems("Signed-off-by: A at 10.1." + "2.3", commit_message=True) == ["private IP ['10.1.2.3']"]
    noreply = "thanks 1+a" + "@users.noreply.github.com"
    assert line_problems(noreply, commit_message=True) == []
    assert line_problems(noreply) == ["email address"]
    assert SECRET.search('password = "' + 'hunter2"')
    assert SECRET.search('{"token": "' + 'abc"}')
    assert not SECRET.search('token = ""')
    assert not SECRET.search("password = os.environ['X']")


def test_walk_finds_the_sources():
    names = {str(rel) for rel, _ in repo_text_files()}
    assert "pyproject.toml" in names
    assert "README.md" in names


def test_no_robot_identifiers_in_the_repository():
    problems = []
    for rel, text in repo_text_files():
        for number, line in enumerate(text.splitlines(), 1):
            problems += [f"{rel}:{number}: {problem}" for problem in line_problems(line)]
    assert not problems, "\n".join(problems)


def test_no_robot_identifiers_in_the_git_history():
    if not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    examples = set(Path(__file__).read_text().splitlines())
    problems, known = [], []
    for where, line in history_lines():
        found = line_problems(line, commit_message=where.startswith("commit messages:"))
        if not found or (where == "history of tests/test_hygiene.py" and line in examples):
            continue
        digest = hashlib.sha256(line.encode()).hexdigest()
        if digest in KNOWN_IN_HISTORY:
            known.append(f"{where}: {KNOWN_IN_HISTORY[digest]}")
        else:
            problems += [f"{where}: {problem}" for problem in found]
    if known:
        warnings.warn("matches kept in the git history:\n" + "\n".join(known))
    assert not problems, "\n".join(problems)
