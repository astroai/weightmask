#!/bin/bash
# Submit the MegaCam CANFAR speed campaign from Mac.
#
# Outer-layer rule (probes 2026-09-09): headless CMD+args are split on spaces
# server-side and `$` triggers group expansion. Every create below therefore
# uses bare tokens only: `git ...` for setup, `/bin/bash <script> <exp> <tag>`
# for measurements (torchsky precedent). No shell metachars, no `$` in args.
#
# Usage:
#   benchmarks/canfar/submit_all.sh setup            # bootstrap clone+checkout (once)
#   benchmarks/canfar/submit_all.sh e0               # control first (waits)
#   benchmarks/canfar/submit_all.sh main             # E1-E7 (waits)
#   benchmarks/canfar/submit_all.sh e8               # winners last (waits)
#   benchmarks/canfar/submit_all.sh all              # setup+e0+main (E8 manual; needs winners)
#   benchmarks/canfar/submit_all.sh submit E4        # one group, no wait
# Append --no-wait to skip measurement polling. Setup still waits for its
# dependent clone/fetch/checkout steps.
set -euo pipefail
RUN_ONE_VERSION="wm27-provenance-v2"

HERE="$(cd "$(dirname "$0")" && pwd)"
MANIFEST="${MANIFEST_PATH:-$HERE/../canfar_experiments/manifest.json}"
PROJECT_MOUNT="${PROJECT_MOUNT:-/arc/projects/mlao/cfhtcast}"
WORK_ROOT="$PROJECT_MOUNT/weightmask-perf"
BOOTSTRAP="${BOOTSTRAP:-$WORK_ROOT/repos/bootstrap2}"
WAIT=1
case " $* " in *" --no-wait "*) WAIT=0;; esac

manifest_py() { python3 -c "import json,sys; m=json.load(open('$MANIFEST')); $1"; }
SHA="$(manifest_py "print(m['code']['pinned_sha'])")"
MANIFEST_FILE_SHA="$(python3 -c "import hashlib; print(hashlib.sha256(open('$MANIFEST','rb').read()).hexdigest())")"
RUNNER_REF="$(manifest_py "print(m['runner']['ref'])")"
RUNNER_VERSION="$(manifest_py "print(m['runner']['version'])")"
RUNNER_SHA256="$(manifest_py "print(m['runner']['sha256'])")"
VALIDATOR_SHA256="$(manifest_py "print(m['runner']['validator_sha256'])")"
LOCAL_RUNNER_SHA256="$(python3 -c "import hashlib; print(hashlib.sha256(open('$HERE/run_one.sh','rb').read()).hexdigest())")"
LOCAL_VALIDATOR_SHA256="$(python3 -c "import hashlib; print(hashlib.sha256(open('$HERE/manifest.py','rb').read()).hexdigest())")"
if [ "$RUNNER_VERSION" != "$RUN_ONE_VERSION" ]; then
    echo "runner version mismatch: manifest=$RUNNER_VERSION script=$RUN_ONE_VERSION" >&2
    exit 1
fi
if [ "$RUNNER_SHA256" != "$LOCAL_RUNNER_SHA256" ]; then
    echo "runner SHA mismatch: manifest=$RUNNER_SHA256 script=$LOCAL_RUNNER_SHA256" >&2
    exit 1
fi
if [ "$VALIDATOR_SHA256" != "$LOCAL_VALIDATOR_SHA256" ]; then
    echo "validator SHA mismatch: manifest=$VALIDATOR_SHA256 script=$LOCAL_VALIDATOR_SHA256" >&2
    exit 1
fi
IMAGE="$(manifest_py "print(m['defaults']['image'])")"
CPU="$(manifest_py "print(m['defaults'].get('cpu',8))")"
MEM="$(manifest_py "print(m['defaults'].get('memory_gb',32))")"
REPO="https://github.com/astroai/weightmask.git"

grab_id() { grep -oE 'ID: [a-z0-9]+' | head -n 1 | awk '{print $2}'; }

wait_for() { # session_id
    [ -n "${1:-}" ] || { echo "wait_for: empty session id"; return 1; }
    local id="$1" st=""
    for _ in $(seq 1 120); do
        st="$(canfar info "$id" 2>/dev/null | grep -E 'Status' | head -n 1 || true)"
        echo "  $id: $st"
        case "$st" in *Completed*) return 0;; *Failed*|*Error*) echo "JOB FAILED: $id"; return 1;; esac
        sleep 60
    done
    echo "TIMEOUT waiting for $id"; return 1
}

do_setup() {
    echo "== setup: current runner $RUNNER_REF@$RUNNER_SHA256; science $SHA =="
    local out id
    if out="$(canfar create headless "$IMAGE" --name wm-bootstrap --cpu 1 --memory 4 -- git clone "$REPO" "$BOOTSTRAP")"; then
        echo "$out"
        id="$(echo "$out" | grab_id)"
        wait_for "$id" || true
    else
        echo "bootstrap exists; reusing $BOOTSTRAP"
    fi
    out="$(canfar create headless "$IMAGE" --name wm-fetch --cpu 1 --memory 4 -- git -C "$BOOTSTRAP" fetch origin)"
    echo "$out"
    wait_for "$(echo "$out" | grab_id)"
    out="$(canfar create headless "$IMAGE" --name wm-checkout-runner --cpu 1 --memory 4 -- git -C "$BOOTSTRAP" checkout -B runner "origin/$RUNNER_REF")"
    echo "$out"
    wait_for "$(echo "$out" | grab_id)"
    out="$(canfar create headless "$IMAGE" --name wm-verify --cpu 1 --memory 4 -- git -C "$BOOTSTRAP" rev-parse HEAD)"
    echo "$out"
    wait_for "$(echo "$out" | grab_id)"
    out="$(canfar create headless "$IMAGE" --name wm-verify-run-one --cpu 1 --memory 4 -- git -C "$BOOTSTRAP" grep -F "$RUNNER_VERSION" -- benchmarks/canfar/run_one.sh)"
    echo "$out"
    wait_for "$(echo "$out" | grab_id)"
    out="$(canfar create headless "$IMAGE" --name wm-verify-runner-files --cpu 1 --memory 4 -- git -C "$BOOTSTRAP" ls-files --error-unmatch benchmarks/canfar/run_one.sh benchmarks/canfar/manifest.py)"
    echo "$out"
    wait_for "$(echo "$out" | grab_id)"
    echo "setup done"
}

submit_job() { # exp_id job_tag -> echoes session id
    local exp="$1" tag="$2" name out
    if ! python3 "$HERE/manifest.py" "$MANIFEST" "$exp"; then
        return 1
    fi
    name="wm-$(echo "$exp-$tag" | tr 'A-Z' 'a-z')"
    local keep=0
    case "$exp" in E0|E8) keep=1;; esac
    local checkout
    checkout="$(manifest_py "print(next(x for x in m['groups'] if x['exp_id']=='$exp').get('checkout') or '')")"
    case "$checkout" in ''|'TBD'*|'None') checkout="$SHA";; esac
    local env_args=(--env "MANIFEST_SHA=$SHA" --env "MANIFEST_FILE_SHA=$MANIFEST_FILE_SHA" --env "RUNNER_VERSION=$RUNNER_VERSION" --env "RUNNER_SHA256=$RUNNER_SHA256" --env "VALIDATOR_SHA256=$VALIDATOR_SHA256" --env "CHECKOUT_REF=$checkout" --env "KEEP_ALL=$keep" --env "PROJECT_MOUNT=$PROJECT_MOUNT")
    while IFS= read -r kv; do env_args+=(--env "$kv"); done < <(python3 -c "
import json
m = json.load(open('$MANIFEST'))
g = next(x for x in m['groups'] if x['exp_id'] == '$exp')
for k, v in g.get('env', {}).items(): print(k + '=' + str(v))
for k, v in next(j for j in g['jobs'] if j['tag'] == '$tag').get('env', {}).items(): print(k + '=' + str(v))
")
    # The login of a private image registry stays out of these arguments, where the process list and the
    # session's description would show it. The client sends it by itself, from its own configuration.
    echo "== submit $name (keep=$keep) ==" >&2
    out="$(canfar create headless "$IMAGE" --name "$name" --cpu "$CPU" --memory "$MEM" \
        "${env_args[@]}" -- /bin/bash "$BOOTSTRAP/benchmarks/canfar/run_one.sh" "$exp" "$tag")"
    echo "$out" >&2
    echo "$out" | grab_id
}

submit_group() { # exp_id: one headless job per manifest entry, echoes every id
    local exp="$1" tags t
    tags="$(manifest_py "print(' '.join(j['tag'] for j in next(x for x in m['groups'] if x['exp_id']=='$exp')['jobs']))")"
    for t in $tags; do submit_job "$exp" "$t" || return 1; done
}

run_group() {
    local ids id failed=0
    ids="$(submit_group "$1")" || return 1
    if [ "$WAIT" -eq 1 ]; then
        for id in $ids; do wait_for "$id" || failed=1; done
    fi
    return "$failed"
}

phase_e0() { run_group E0; }
phase_main() { local e; for e in E1 E2 E3 E4 E5 E6 E7; do run_group "$e" || return 1; done; }
phase_e8() { run_group E8; }

case "${1:-}" in
    setup) do_setup;;
    e0) phase_e0;;
    main) phase_main;;
    e8) phase_e8;;
    submit) submit_group "${2:?group id}";;
    all) do_setup; phase_e0; phase_main; echo "E8 left manual (needs winners).";;
    *) echo "usage: $0 {setup|e0|main|e8|submit <G>|all} [--no-wait]"; exit 1;;
esac
