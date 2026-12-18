#!/usr/bin/env bash
# Repo-specific part of the Stitch PR pipeline (obs-face-deface).
#   ci.sh setup  fetch ONNX Runtime headers so Claude can build the Linux relay + core and run ctest
#   ci.sh check  the merge gate; exit 0 = pass. Writes $RUNNER_TEMP/stitch-ci.md
# Gate: this repo's own CI on the PR head ($HEAD_SHA), not a rebuild here.
#   - REQUIRED check must exist and succeed (build-linux.yml).
#   - Every other check on that commit (e.g. the Windows build, once it is on main) must not fail.
#   - The stitch-pr workflow's own jobs are ignored.
set -uo pipefail
out="${RUNNER_TEMP:-/tmp}/stitch-ci.md"
REQUIRED="Linux x64 Build & Test (relay + core)"
OWN_JOBS='^(plan|gate-main|process.*)$'
WAIT_MINUTES=60
REQUIRED_WORKFLOW=build-linux.yml   # dispatched on the branch if REQUIRED never appears
DISPATCH_AFTER_MINUTES=3

case "${1:-}" in
setup)
  set -e
  script=relay/deploy/setup-linux-lxc.sh
  ver=$(sed -n 's/^ORT_VERSION="\(.*\)"$/\1/p' "$script")
  sha=$(sed -n 's/^ORT_SHA256="\(.*\)"$/\1/p' "$script")
  dir=external/onnxruntime-linux-gpu
  if [ ! -f "$dir/include/onnxruntime_c_api.h" ]; then
    archive="onnxruntime-linux-x64-gpu-${ver}.tgz"
    curl -fsSL --retry 3 -o "${RUNNER_TEMP:-/tmp}/$archive" \
      "https://github.com/microsoft/onnxruntime/releases/download/v${ver}/${archive}"
    [ -n "$sha" ] && echo "${sha}  ${RUNNER_TEMP:-/tmp}/$archive" | sha256sum -c -
    mkdir -p "$dir"
    tar -xzf "${RUNNER_TEMP:-/tmp}/$archive" --strip-components=1 -C "$dir" --wildcards '*/include/*'
    rm -f "${RUNNER_TEMP:-/tmp}/$archive"
  fi
  ;;
check)
  sha="${HEAD_SHA:-$(git rev-parse HEAD)}"
  start=$(date +%s); deadline=$(( start + WAIT_MINUTES * 60 )); dispatched=false
  while :; do
    runs=$(gh api "repos/$GITHUB_REPOSITORY/commits/$sha/check-runs?per_page=100" |
      jq --arg own "$OWN_JOBS" '[.check_runs[] | select(.name | test($own) | not) | {name, status, conclusion, html_url}]') || runs='[]'
    have_required=$(jq --arg r "$REQUIRED" 'any(.[]; .name == $r)' <<<"$runs")
    pending=$(jq '[.[] | select(.status != "completed")] | length' <<<"$runs")
    if [ "$have_required" = true ] && [ "$pending" = 0 ]; then break; fi
    # Heads pushed before the CI existed (or pushes that did not trigger it) never get the check:
    # run the CI on the branch ourselves; its check lands on the same head commit.
    if [ "$have_required" != true ] && [ "$dispatched" = false ] && [ -n "${BRANCH:-}" ] \
       && [ $(( $(date +%s) - start )) -ge $(( DISPATCH_AFTER_MINUTES * 60 )) ]; then
      echo "::notice::\`$REQUIRED\` missing on ${sha:0:7}; dispatching $REQUIRED_WORKFLOW on $BRANCH"
      gh workflow run "$REQUIRED_WORKFLOW" -R "$GITHUB_REPOSITORY" --ref "$BRANCH" || echo "::warning::dispatch failed (is $REQUIRED_WORKFLOW on $BRANCH?)"
      dispatched=true
    fi
    if [ "$(date +%s)" -ge "$deadline" ]; then break; fi
    sleep 30
  done

  rc=0
  {
    echo "### Gate: obs-face-deface checks on \`${sha:0:7}\`"
    if [ "$have_required" != true ]; then
      echo "- **FAIL**: required check \`$REQUIRED\` never appeared (is build-linux.yml on main?)"; rc=1
    fi
    if [ "$pending" != 0 ]; then
      echo "- **FAIL**: $pending check(s) still running after ${WAIT_MINUTES} min"; rc=1
    fi
    jq -r '.[] | "- \(.name): \(.conclusion // .status)"' <<<"$runs"
    bad=$(jq '[.[] | select(.status == "completed" and (.conclusion | IN("success", "skipped", "neutral") | not))] | length' <<<"$runs")
    if [ "$bad" != 0 ]; then
      echo; echo "Failed checks:"
      jq -r '.[] | select(.status == "completed" and (.conclusion | IN("success", "skipped", "neutral") | not)) | "- [\(.name)](\(.html_url))"' <<<"$runs"
      rc=1
    fi
    # Once both the DBNet text detector and the Windows CI are in, Windows ctest must run text_detector too.
    win=.github/workflows/build-windows.yml
    if [ -f "$win" ] && grep -rqs 'NAME text_detector' --include=CMakeLists.txt . \
       && ! grep -q 'text_detector' "$win"; then
      echo "- **FAIL**: \`text_detector\` is a ctest target but \`$win\`'s ctest filter does not run it"; rc=1
    fi
    if [ "$rc" = 0 ]; then
      jq -e --arg r "$REQUIRED" 'any(.[]; .name == $r and .conclusion == "success")' <<<"$runs" >/dev/null || { echo "- **FAIL**: \`$REQUIRED\` did not succeed"; rc=1; }
    fi
  } >"$out"
  cat "$out"
  exit $rc
  ;;
*)
  echo "usage: $0 setup|check" >&2; exit 2
  ;;
esac
