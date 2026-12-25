#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
yesterday=${YESTERDAY_JAR:-"$HOME/deep-storage/code/apps/yesterday-library/yesterday-quantum-simulator/target/yesterday-1.0.0.jar"}
for jar in "$yesterday"; do
    [[ -r "$jar" ]] || { echo "Missing dependency: $jar" >&2; exit 1; }
done
build=$(mktemp -d)
trap 'rm -f "$build/experiment.jar"; rmdir "$build"' EXIT
kotlinc Audit.kt Meson.kt ../../../../skuld-lib/kotlin/QuantumPrimitive.kt Output.kt -classpath "$yesterday" -jvm-target 21 \
    -include-runtime -d "$build/experiment.jar"
main=MesonKt
if [[ ${1:-} == --audit ]]; then main=AuditKt; shift; fi
java -Xmx1g -cp "$build/experiment.jar:$yesterday" "$main" "$PWD" "$@"
