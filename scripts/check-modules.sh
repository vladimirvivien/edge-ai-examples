#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ACTION="${1:-all}"

usage() {
  cat <<'EOF'
Usage: scripts/check-modules.sh <action>

Actions:
  list        Print discovered Go module directories
  tidy        Run 'go mod tidy' in each module
  tidy-check  Run 'go mod tidy' and fail if go.mod/go.sum changed
  fix         Run 'go fix ./...' in each module
  fmt         Run 'go fmt ./...' in each module
  fmt-check   Run 'go fix ./...' and 'go fmt ./...' and fail on diff
  build       Run 'CGO_ENABLED=0 go build ./...' in each module
  vet         Run 'go vet ./...' in each module
  test        Run 'go test -race ./...' in each module
  lint        Run 'golangci-lint run' with root .golangci.yml in each module
  clean       Run 'go clean ./...' in each module
  all         Run fix, fmt, build, vet, test, and lint across all modules
EOF
}

is_linux() {
  [[ "$(uname -s)" == "Linux" ]]
}

discover_modules() {
  local mod
  while IFS= read -r mod; do
    [[ -n "$mod" ]] || continue
    dirname "$mod"
  done < <(
    cd "$ROOT_DIR" && \
    find . -name 'go.mod' \
      -not -path './.git/*' \
      -not -path './.jj/*' \
      -not -path '*/vendor/*' \
      | LC_ALL=C sort
  )
}

run_action_in_module() {
  local action="$1"
  local rel_dir="$2"
  local abs_dir="$ROOT_DIR/${rel_dir#./}"

  if [[ -f "$abs_dir/.linux-only" ]] && ! is_linux; then
    echo "==> [$rel_dir] skipping (Linux-only module on $(uname -s))"
    return 0
  fi

  echo "==> [$rel_dir] $action"
  case "$action" in
    tidy)
      (cd "$abs_dir" && go mod tidy)
      ;;
    tidy-check)
      (cd "$abs_dir" && go mod tidy)
      if ! (cd "$ROOT_DIR" && git diff --exit-code -- "${rel_dir#./}/go.mod" "${rel_dir#./}/go.sum"); then
        echo "ERROR: $rel_dir/go.mod or go.sum is not tidy. Run 'make tidy' locally." >&2
        return 1
      fi
      ;;
    fix)
      (cd "$abs_dir" && go fix ./...)
      ;;
    fmt)
      (cd "$abs_dir" && go fmt ./...)
      ;;
    fmt-check)
      (cd "$abs_dir" && go fix ./... && go fmt ./...)
      if ! (cd "$ROOT_DIR" && git diff --exit-code -- "${rel_dir#./}"); then
        echo "ERROR: $rel_dir has pending go fix or go fmt edits. Run 'make fix fmt' locally." >&2
        return 1
      fi
      ;;
    build)
      (cd "$abs_dir" && CGO_ENABLED=0 go build ./...)
      ;;
    vet)
      (cd "$abs_dir" && go vet ./...)
      ;;
    test)
      (cd "$abs_dir" && go test -race ./...)
      ;;
    lint)
      (cd "$abs_dir" && golangci-lint run --config "$ROOT_DIR/.golangci.yml" ./...)
      ;;
    clean)
      (cd "$abs_dir" && go clean ./...)
      ;;
    *)
      echo "ERROR: unknown action '$action'" >&2
      usage >&2
      return 2
      ;;
  esac
}

run_step() {
  local action="$1"
  local modules=()
  local dir

  while IFS= read -r dir; do
    [[ -n "$dir" ]] || continue
    modules+=("$dir")
  done < <(discover_modules)

  if [[ "${#modules[@]}" -eq 0 ]]; then
    echo "No Go modules discovered; nothing to run for '$action'."
    return 0
  fi

  if [[ "$action" == "list" ]]; then
    printf '%s\n' "${modules[@]}"
    return 0
  fi

  for dir in "${modules[@]}"; do
    run_action_in_module "$action" "$dir"
  done
}

case "$ACTION" in
  -h|--help|help)
    usage
    ;;
  all)
    for step in fix fmt build vet test lint; do
      run_step "$step"
    done
    ;;
  list|tidy|tidy-check|fix|fmt|fmt-check|build|vet|test|lint|clean)
    run_step "$ACTION"
    ;;
  *)
    echo "ERROR: unknown action '$ACTION'" >&2
    usage >&2
    exit 2
    ;;
esac
