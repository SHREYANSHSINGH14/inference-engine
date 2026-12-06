#!/usr/bin/env bash
# Checks that batching changes nothing: each prompt run alone must produce the same
# greedy text as when it shares passes with the others, at every row budget.
#
#   scripts/check_batch.sh                # normal build
#   RACE=1 scripts/check_batch.sh         # race detector build (much slower)
#   MAX=10 BUDGETS="2 64" scripts/check_batch.sh
#
# Budgets smaller than a prompt force chunked prefill; budget 1 also means decode
# rows compete for a single row, so sessions take turns.
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

max=${MAX:-20}
budgets=${BUDGETS:-"1 3 8 32"}

cat > "$work/prompts.txt" <<'EOF'
The capital of France is
Once upon a time, in a small village,
def fibonacci(n):
The three primary colors are red,
EOF
n=$(wc -l < "$work/prompts.txt")

build=(go build)
[[ "${RACE:-0}" == 1 ]] && build+=(-race)
(cd "$root" && "${build[@]}" -o "$work/llama" ./cmd/llama)

# text <output> <index>: the generated text of request <index> (the line after its header)
text() { grep -A1 "^\[$2\] " "$1" | tail -n1; }

run() { (cd "$root" && "$work/llama" -temp 0 -max "$max" "$@"); }

echo "== solo: $n prompts, one at a time"
for ((i = 0; i < n; i++)); do
	sed -n "$((i + 1))p" "$work/prompts.txt" > "$work/one.txt"
	run -prompts "$work/one.txt" > "$work/solo.out"
	text "$work/solo.out" 0 > "$work/solo.$i"
	echo "  [$i] $(cat "$work/solo.$i")"
done

fail=0
for b in $budgets; do
	run -budget "$b" -prompts "$work/prompts.txt" > "$work/batch.out"
	result="ok"
	for ((i = 0; i < n; i++)); do
		if [[ "$(text "$work/batch.out" "$i")" != "$(cat "$work/solo.$i")" ]]; then
			result="MISMATCH on prompt $i"
			fail=1
		fi
	done
	echo "== batched, budget $b: $result  ($(grep '^generated' "$work/batch.out" | sed 's/.*in //'))"
done

if [[ $fail == 1 ]]; then
	echo "FAIL"
	exit 1
fi
echo "PASS"
