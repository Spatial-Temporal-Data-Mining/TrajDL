#!/usr/bin/env bash
# One-click reproducibility verifier.
#
# What this is: a thin orchestration layer over the repository's existing
# gate scripts.  It adds NO checks and NO judgement logic of its own — every
# verdict below is the gate's own output, relayed verbatim plus its exit code.
# If you disagree with a verdict, argue with the gate script, not with this
# wrapper.
#
# Gate tiers covered (this is the deliberate scope boundary):
#   compliance  compliance pytest gates over the shipped py_tests/compliance/
#               root, plus the contributor-zone root of the same tests when
#               this checkout carries it (author clone)
#   matrix      machine-checked compliance matrix — the full decision-point
#               census with a PASS/FAIL/WARN/SKIP/NA/ERR tally
#   ast-lock    AST semantic lock over the comment/docstring-normalized face
#   verbatim    verbatim-overlap license gate against the upstream baseline
#               snapshots; on a plain clone the snapshots are absent and the
#               gate itself reports a loud SKIP and stays green (its own
#               documented degradation semantics, relayed here unchanged)
#   rust        cargo test
#   ruff        pinned ruff lint — ADVISORY surface only: the current tip
#               carries a registered set of pre-existing findings; ruff never
#               decides the overall verdict here (it stays visible in the
#               table so new findings are still your business)
#
# Contributor zone absent (open-source release form): the matrix, ast-lock and
# verbatim gates report a loud SKIP (their checker tools ship in the
# contributor zone, dev/scripts/audit/), the compliance gate runs the shipped
# root alone, and the dev/scripts/verify.sh twin keeps the full dual wiring
# for contributor clones.
#
# Out of scope by design: the full functional test suite (py_tests/ beyond the
# compliance gates) belongs to the development workflow, not to this verifier.
#
# Usage:
#   bash verify.sh                        # all gates, then a summary table
#   VERIFY_ONLY=matrix bash verify.sh     # one gate (comma-separated list ok)
#   VERIFY_PY=/path/to/python bash verify.sh   # explicit interpreter
#
# Runtime: the Python gates take minutes; the Rust gate additionally needs a
# cargo build and is slower on a cold cache.  Everything reads the checkout
# read-only except the matrix gate, which regenerates its snapshot files.
#
# Exit code: 0 = every selected substantive gate passed (SKIPs are allowed and
# shown with their reason); 1 = at least one substantive gate failed; 2 = the
# verifier itself could not start (no usable interpreter, bad VERIFY_ONLY).

set -uo pipefail  # deliberately NOT -e: every gate runs, the summary decides

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT" || exit 2

die() { printf '%s\n' "$@" >&2; exit 2; }

# --------------------------------------------------------------------------
# Interpreter discovery.  The gates import the package under test, so a bare
# system interpreter would misreport the environment; we refuse instead.
# --------------------------------------------------------------------------
PY="${VERIFY_PY:-}"
if [ -z "$PY" ]; then
  if [ -n "${VIRTUAL_ENV:-}" ] && [ -x "${VIRTUAL_ENV}/bin/python" ]; then
    PY="${VIRTUAL_ENV}/bin/python"
  elif [ -x .venv/bin/python ]; then
    PY=.venv/bin/python
  elif [ -x venv/bin/python ]; then
    PY=venv/bin/python
  fi
else
  [ -x "$PY" ] || die "VERIFY_PY=$PY is not an executable"
fi
[ -n "$PY" ] || die "No usable Python environment found.
Looked in: \$VIRTUAL_ENV/bin/python, then .venv/bin/python, then venv/bin/python
(repo root).  Create one first, e.g.:
  python3 -m venv .venv && . .venv/bin/activate
  pip install -e .            # builds/installs the Rust extension too,
                              # or use 'uv sync' / a built wheel instead
then re-run: bash verify.sh"

"$PY" -c "import pytest" >/dev/null 2>&1 \
  || die "Interpreter $PY has no pytest; install the dev environment first
(e.g. 'uv sync' or 'pip install -e \".[dev]\"' inside the venv)."

# Anchor every gate to THIS checkout: the compliance gates resolve repo paths
# through TRAJDL_REPO_ROOT, and PYTHONPATH makes this checkout's own python/
# tree the package provider even when the venv carries an editable install
# pointing elsewhere.
export TRAJDL_REPO_ROOT="$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT/python${PYTHONPATH:+:$PYTHONPATH}"

# --------------------------------------------------------------------------
# Gate registry and bookkeeping (indexed arrays: bash 3 compatible)
# --------------------------------------------------------------------------
GATES=(compliance matrix ast-lock verbatim rust ruff)
STATUS=()
NOTE=()
for _g in "${GATES[@]}"; do STATUS+=("") NOTE+=(""); done

idx_of() {
  local i
  for i in "${!GATES[@]}"; do
    [ "${GATES[$i]}" = "$1" ] && { echo "$i"; return; }
  done
  echo "-1"
}

set_status() {
  local i
  i="$(idx_of "$1")"
  STATUS[$i]="$2"
  NOTE[$i]="$3"
}

if [ -n "${VERIFY_ONLY:-}" ]; then
  IFS=',' read -r -a SELECTED <<< "$VERIFY_ONLY"
  for _w in "${SELECTED[@]}"; do
    [ "$(idx_of "$_w")" != "-1" ] \
      || die "unknown gate '$_w' in VERIFY_ONLY; valid gates: ${GATES[*]}"
  done
else
  SELECTED=("${GATES[@]}")
fi
gate_selected() {
  local g
  for g in "${SELECTED[@]}"; do [ "$g" = "$1" ] && return 0; done
  return 1
}

# --------------------------------------------------------------------------
# Gate 1: compliance pytest (dual root)
# --------------------------------------------------------------------------
gate_compliance() {
  local out rc last roots
  # Existence short-circuit (same idiom as the commit-msg hook): the
  # contributor-zone root rides when present, the shipped root alone runs
  # without it (open-source release form).
  if [ -d dev/py_tests/compliance ]; then
    roots=(dev/py_tests/compliance py_tests/compliance)
  else
    roots=(py_tests/compliance)
  fi
  echo "+ $PY -m pytest ${roots[*]} -m '' -q"
  out="$("$PY" -m pytest "${roots[@]}" -m "" -q 2>&1)"
  rc=$?
  printf '%s\n' "$out"
  if [ $rc -eq 0 ]; then
    last="$(printf '%s\n' "$out" | grep -E 'passed|failed|error' | tail -1)"
    set_status compliance PASS "${last:-pytest exit 0}"
  else
    set_status compliance FAIL "pytest exit $rc (see output above)"
  fi
}

# --------------------------------------------------------------------------
# Gate 2: machine compliance matrix
# check_compliance.py always exits 0 by design; its binding verdict line is
# the "PASS=.. FAIL=.. ERR=.." tally it prints.  We relay that tally — this
# adds no new criterion, it reads the gate's own numbers (FAIL=0 and ERR=0).
# --------------------------------------------------------------------------
gate_matrix() {
  local out rc tally fail err total
  if [ ! -f dev/scripts/audit/check_compliance.py ]; then
    set_status matrix SKIP "checker ships in the contributor zone (dev/scripts/audit/); absent in this checkout — open-source release form"
    return
  fi
  echo "+ $PY dev/scripts/audit/check_compliance.py"
  out="$("$PY" dev/scripts/audit/check_compliance.py 2>&1)"
  rc=$?
  printf '%s\n' "$out"
  if [ $rc -ne 0 ]; then
    set_status matrix FAIL "checker exit $rc (see output above)"
    return
  fi
  tally="$(printf '%s\n' "$out" | grep -E 'FAIL=[0-9]+' | tail -1)"
  if [ -z "$tally" ]; then
    set_status matrix FAIL "verdict tally line not printed — fail closed"
    return
  fi
  fail="$(printf '%s' "$tally" | grep -oE 'FAIL=[0-9]+' | tail -1 | cut -d= -f2)"
  err="$(printf '%s' "$tally" | grep -oE 'ERR=[0-9]+' | tail -1 | cut -d= -f2)"
  total="$(printf '%s' "$tally" | grep -oE '[0-9]+' | head -1)"
  if [ "${fail:-x}" != "0" ] || [ "${err:-x}" != "0" ]; then
    set_status matrix FAIL "FAIL=$fail ERR=$err of $total decision points"
  else
    set_status matrix PASS "$total decision points, FAIL=0 ERR=0 (WARN/SKIP/NA relayed above)"
  fi
}

# --------------------------------------------------------------------------
# Gate 3: AST semantic lock (exit code is the verdict)
# --------------------------------------------------------------------------
gate_ast_lock() {
  local out rc
  if [ ! -f dev/scripts/audit/p4_ast_lock.py ]; then
    set_status ast-lock SKIP "checker ships in the contributor zone (dev/scripts/audit/); absent in this checkout — open-source release form"
    return
  fi
  echo "+ $PY dev/scripts/audit/p4_ast_lock.py"
  out="$("$PY" dev/scripts/audit/p4_ast_lock.py 2>&1)"
  rc=$?
  printf '%s\n' "$out"
  if [ $rc -eq 0 ]; then
    set_status ast-lock PASS "AST lock matches the baseline"
  else
    set_status ast-lock FAIL "AST drift or checker error (exit $rc)"
  fi
}

# --------------------------------------------------------------------------
# Gate 4: verbatim-overlap license gate
# The gate prints its own status line ("verbatim gate: PASS|SKIP|FAIL") and
# encodes the binding rule in its exit code (FAIL -> 1, PASS and SKIP -> 0).
# SKIP is its documented degradation when the upstream snapshot directory is
# not adjacent to this checkout — relayed as SKIP with the reason, not hidden.
# --------------------------------------------------------------------------
gate_verbatim() {
  local out rc status
  if [ ! -f dev/scripts/audit/verbatim_scan.py ]; then
    set_status verbatim SKIP "checker ships in the contributor zone (dev/scripts/audit/); absent in this checkout — open-source release form"
    return
  fi
  echo "+ $PY dev/scripts/audit/verbatim_scan.py --gate"
  out="$("$PY" dev/scripts/audit/verbatim_scan.py --gate 2>&1)"
  rc=$?
  printf '%s\n' "$out"
  if [ $rc -ne 0 ]; then
    set_status verbatim FAIL "verbatim gate exit $rc (overlap above ceiling; see output)"
    return
  fi
  status="$(printf '%s\n' "$out" | sed -n 's/^verbatim gate: //p' | tail -1)"
  case "$status" in
    PASS) set_status verbatim PASS "all pair ceilings held" ;;
    SKIP) set_status verbatim SKIP "upstream baseline snapshots not adjacent to this checkout (plain-clone face — the gate's own degrade-to-green semantics)" ;;
    *)    set_status verbatim FAIL "status line 'verbatim gate: ...' not printed — fail closed" ;;
  esac
}

# --------------------------------------------------------------------------
# Gate 5: Rust tests (cargo command as documented in the contributor-zone AGENTS guide)
# --------------------------------------------------------------------------
gate_rust() {
  if ! command -v cargo >/dev/null 2>&1; then
    set_status rust SKIP "cargo toolchain not installed"
    return
  fi
  local out rc libdir pydir passed failed
  # Same environment the dev full-gate script sets for the Rust face: the
  # libpython search path of the selected interpreter, and that interpreter
  # first on PATH so the extension build script sees the same Python.
  libdir="$("$PY" -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR") or "")' 2>/dev/null)"
  [ -n "$libdir" ] && export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$libdir"
  pydir="$(dirname "$("$PY" -c 'import sys; print(sys.executable)')")"
  echo "+ cargo test"
  out="$(PATH="$pydir:$PATH" cargo test 2>&1)"
  rc=$?
  printf '%s\n' "$out"
  if [ $rc -eq 0 ]; then
    passed="$(printf '%s\n' "$out" | grep -E '^test result' | grep -oE '[0-9]+ passed' | awk '{s+=$1} END {print s+0}')"
    failed="$(printf '%s\n' "$out" | grep -E '^test result' | grep -oE '[0-9]+ failed' | awk '{s+=$1} END {print s+0}')"
    set_status rust PASS "$passed passed, $failed failed"
  else
    set_status rust FAIL "cargo test exit $rc (see output above)"
  fi
}

# --------------------------------------------------------------------------
# Gate 6 (ADVISORY): pinned ruff lint — never decides the overall verdict
# --------------------------------------------------------------------------
gate_ruff() {
  if ! command -v uvx >/dev/null 2>&1; then
    set_status ruff SKIP "uvx not installed (advisory surface only)"
    return
  fi
  local out rc found
  echo "+ uvx ruff@0.16.8 check ."
  out="$(uvx ruff@0.16.8 check . 2>&1)"
  rc=$?
  printf '%s\n' "$out"
  if [ $rc -eq 0 ]; then
    set_status ruff PASS "no findings"
  else
    found="$(printf '%s\n' "$out" | grep -oE 'Found [0-9]+ error' | grep -oE '[0-9]+' | tail -1)"
    if [ -n "$found" ]; then
      set_status ruff RED "$found finding(s) printed above; the tip carries a registered set of pre-existing ones — advisory surface, not counted in the overall verdict"
    else
      set_status ruff SKIP "ruff could not be executed (exit $rc) — advisory surface"
    fi
  fi
}

# --------------------------------------------------------------------------
# Run the selected gates, then summarize.
# --------------------------------------------------------------------------
run_if_selected() {
  gate_selected "$1" || return 0
  echo
  echo "=============================================="
  echo "==== gate: $1"
  echo "=============================================="
  "gate_${1//-/_}"   # gate names use '-', bash function names use '_'
}

echo "TrajDL one-click verification"
echo "checkout: $REPO_ROOT"
echo "python:   $PY ($("$PY" -V 2>&1))"
echo "gates:    ${SELECTED[*]}"

run_if_selected compliance
run_if_selected matrix
run_if_selected ast-lock
run_if_selected verbatim
run_if_selected rust
run_if_selected ruff

echo
echo "=============================================="
echo "==== summary"
echo "=============================================="
printf '%-12s %-6s %s\n' GATE STATUS NOTE
OVERALL=0
for g in "${SELECTED[@]}"; do
  i="$(idx_of "$g")"
  # Fail closed: a selected gate without a recorded status is a failure of
  # the run itself (e.g. an internal dispatch error), never a silent green.
  if [ -z "${STATUS[$i]}" ]; then
    STATUS[$i]="FAIL"
    NOTE[$i]="no status recorded for this gate — fail closed"
  fi
  printf '%-12s %-6s %s\n' "$g" "${STATUS[$i]}" "${NOTE[$i]}"
  # Advisory ruff never reddens the verdict; SKIPs never redden it either.
  if [ "$g" != ruff ] && [ "${STATUS[$i]}" = FAIL ]; then
    OVERALL=1
  fi
done
echo
if [ $OVERALL -eq 0 ]; then
  echo "OVERALL: PASS (FAIL=0 on the executed substantive gates; SKIPs listed above carry their reasons)"
else
  echo "OVERALL: FAIL — at least one substantive gate failed; see the gate sections above"
fi
exit $OVERALL
