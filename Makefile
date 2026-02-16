.PHONY: setup build run headless clean rebuild

# First time on a fresh VPS
setup:
	bash setup.sh

# Build release binary
build:
	cargo build --release

# Run the TUI
run:
	cargo run --release

# Run headless (JSON to stdout)
headless:
	CLAW_HEADLESS=true cargo run --release

# Clean build artifacts
clean:
	cargo clean

# Full rebuild from scratch
rebuild: clean build
