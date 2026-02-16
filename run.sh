#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BINARY="$SCRIPT_DIR/target/release/claw"

# Build if binary doesn't exist
if [ ! -f "$BINARY" ]; then
    echo "Binary not found. Building..."
    cd "$SCRIPT_DIR"
    export PATH="$HOME/.cargo/bin:$PATH"
    cargo build --release
fi

# Pass all arguments through
exec "$BINARY" "$@"
