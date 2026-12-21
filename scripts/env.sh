#!/usr/bin/env bash
# Load from Bash with: source scripts/env.sh
if [[ $0 == "${BASH_SOURCE[0]}" ]]; then
    printf '%s\n' '请用 source scripts/env.sh 加载环境。' >&2
    exit 1
fi

_aps_configure_environment() {
    local -
    local repo deps overlay path ref
    repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)" || return

    # ROS setup reads variables that can be unset.
    set +u
    source "${APS_ROS_SETUP:-/opt/ros/humble/setup.bash}" || return
    overlay="${APS_ROS_OVERLAY:-}"
    if [[ -d $overlay ]]; then
        overlay="$overlay/local_setup.bash"
    elif [[ -z $overlay && -f $repo/../../install/local_setup.bash ]]; then
        overlay="$repo/../../install/local_setup.bash"
    fi
    if [[ -n $overlay ]]; then
        source "$overlay" || return
    fi

    path="$repo"
    for deps in "${APS_PYTHON_DEPS:-}" "$repo/.deps" "$repo/../Base2Sensorkit_cal/.deps"; do
        [[ -d $deps ]] || continue
        path="$path:$(cd -- "$deps" && pwd)"
        # The sealed Excalibur environment is distributed separately under .deps/refs.
        for ref in excalibur-main motion3d-0.1.1 minimal extra extra2 builddeps; do
            if [[ -d $deps/refs/$ref ]]; then
                path="$path:$(cd -- "$deps/refs/$ref" && pwd)"
            fi
        done
    done
    export PYTHONPATH="$path${PYTHONPATH:+:$PYTHONPATH}"
}

_aps_configure_environment
