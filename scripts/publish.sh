#!/usr/bin/env bash
#
# publish.sh — build the public tree and commit it onto the public repository's branch.
#
# The development repository carries material that is not published (design documents,
# agent tooling, mock-ups, vendored reference code). Those paths are marked `export-ignore`
# in .gitattributes, and `git archive` leaves them out. This script archives a commit,
# lays the result over a checkout of the public branch, and commits the difference there.
# Nothing is pushed: review the commit, then push it yourself.
#
# Usage:
#   scripts/publish.sh [--remote github] [--branch main] [--source HEAD] [--message "..."]
#
set -euo pipefail

REMOTE="github"; BRANCH="main"; SOURCE="HEAD"; MESSAGE=""
while [ $# -gt 0 ]; do
  case "$1" in
    --remote)  REMOTE="$2"; shift ;;
    --branch)  BRANCH="$2"; shift ;;
    --source)  SOURCE="$2"; shift ;;
    --message) MESSAGE="$2"; shift ;;
    -h|--help) sed -n '2,15p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done

REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "$REPO_ROOT"
SHA="$(git rev-parse --short "$SOURCE")"
[ -n "$MESSAGE" ] || MESSAGE="Release from ${SHA}"

WORK="$(mktemp -d)"
trap 'git worktree remove --force "$WORK/public" >/dev/null 2>&1 || true; rm -rf "$WORK"' EXIT

git fetch "$REMOTE" "$BRANCH"
git worktree add --detach "$WORK/public" "$REMOTE/$BRANCH" >/dev/null

# Replace the public tree with the archive of SOURCE (export-ignore paths are skipped).
find "$WORK/public" -mindepth 1 -maxdepth 1 ! -name .git -exec rm -rf {} +
git archive "$SOURCE" | tar -x -C "$WORK/public"

# The development .gitattributes is not published (it names the export-ignored paths).
# The public tree gets its own, holding only what GitHub needs: notebooks count as
# documentation, so their embedded figure outputs do not dominate the language bar.
cat > "$WORK/public/.gitattributes" <<'EOF'
*.ipynb linguist-documentation
EOF

cd "$WORK/public"
git add -A
# git archive drops submodule pointers; put them back so the public tree still pins them.
git -C "$REPO_ROOT" ls-tree -r "$SOURCE" | awk '$2 == "commit" { print $3, $4 }' | while read -r sub_sha sub_path; do
  rmdir "$sub_path" 2>/dev/null || true
  git update-index --add --cacheinfo "160000,${sub_sha},${sub_path}"
done
if git diff --cached --quiet; then
  echo "Public tree already matches ${SHA}; nothing to commit."
  exit 0
fi
git commit -q -m "$MESSAGE"
NEW="$(git rev-parse HEAD)"
cd "$REPO_ROOT"
git branch -f "public-release" "$NEW"

echo "Committed ${NEW:0:9} on local branch 'public-release' (parent: ${REMOTE}/${BRANCH})."
echo "Review:  git show --stat public-release"
echo "Publish: git push ${REMOTE} public-release:${BRANCH}"
