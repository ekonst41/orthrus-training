#!/usr/bin/env bash
set -euo pipefail

# Run from the repo root. Arguments: flow YAML, flow_map YAML, optional export override.
flow_config=${1:-configs/orthrus-flow.yaml}
map_config=${2:-configs/orthrus-flow-map.yaml}

fail() {
    printf '%s\n' "$1. flow_map was not started." >&2
    exit 1
}

config_value() {
    local value double_quote='^"([^"]*)"[[:space:]]*(#.*)?$'
    local single_quote="^'(([^']|'')*)'[[:space:]]*(#.*)?$"
    value=$(sed -nE "s/^$1[[:blank:]]*:[[:blank:]]*//p" "$flow_config" | tail -n 1)
    value=${value%$'\r'}
    if [[ $value =~ $double_quote ]]; then
        printf '%s\n' "${BASH_REMATCH[1]}"
    elif [[ $value =~ $single_quote ]]; then
        value=${BASH_REMATCH[1]}
        printf '%s\n' "${value//\'\'/\'}"
    else
        printf '%s\n' "$value" | sed -E 's/(^|[[:blank:]]+)#.*$//; s/[[:blank:]]+$//'
    fi
}

final=${3:-}
if [[ -z $final ]]; then
    [[ -r $flow_config ]] || fail "Cannot read $flow_config"
    run_name=$(config_value run_name)
    output_dir=$(config_value output_dir)
    final="${output_dir:-outputs}/${run_name:-qwen3-0.6b}/final"
fi

mkdir -p "$(dirname "$final")"
started=$(mktemp "$(dirname "$final")/.flow-started.XXXXXX")
trap 'rm -f -- "$started"' EXIT

bash scripts/train.sh "$flow_config" || fail "flow training failed"

# This file is written at the end of the export, after all training steps.
[[ "$final/modeling_orthrus.py" -nt "$started" ]] || fail "No fresh flow export at $final"
grep -Eq '"draft_mode"[[:space:]]*:[[:space:]]*"flow"' "$final/config.json" ||
    fail "Invalid flow config at $final"

weights=(model.safetensors)
index="$final/model.safetensors.index.json"
if [[ -f "$index" ]]; then
    mapfile -t weights < <(grep -oE ':[[:space:]]*"[^"]+\.safetensors"' "$index" | cut -d '"' -f2 | sort -u)
fi
(( ${#weights[@]} > 0 )) || fail "No weights listed in $index"
for name in "${weights[@]}"; do
    [[ -s "$final/$name" ]] || fail "Missing or empty weights: $final/$name"
done

printf 'Flow exported to %s. Starting flow_map.\n' "$final"
teacher=${final//\'/\'\'}
bash scripts/train.sh "$map_config" "train.flow_teacher='$teacher'"
