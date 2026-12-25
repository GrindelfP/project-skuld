#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
yesterday=${YESTERDAY_JAR:-"$HOME/deep-storage/code/apps/yesterday-library/yesterday-quantum-simulator/target/yesterday-1.0.0.jar"}
[[ -r "$yesterday" ]] || { echo "Missing dependency: $yesterday" >&2; exit 1; }
build=$(mktemp -d)
trap 'rm -f "$build/experiment.jar"; rmdir "$build"' EXIT
if [[ -z "${JAVA_HOME:-}" && -x /usr/libexec/java_home ]]; then
    export JAVA_HOME="$(/usr/libexec/java_home -v 23)"
fi
kotlinc *.kt -classpath "$yesterday" -jvm-target 22 -include-runtime -d "$build/experiment.jar"
java --enable-native-access=ALL-UNNAMED -Xmx2g -cp "$build/experiment.jar:$yesterday" MesonKt "$PWD" "$@"
