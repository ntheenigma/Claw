.PHONY: setup build run headless clean rebuild llm-start llm-stop

# First time on a fresh VPS
setup:
	bash setup.sh

# Build release binary
build:
	cargo build --release

# Run the TUI (with LLM if Ollama is running)
run:
	cargo run --release

# Run without LLM
run-no-llm:
	cargo run --release -- --no-llm

# Run headless (JSON to stdout)
headless:
	CLAW_HEADLESS=true cargo run --release

# Start Ollama daemon in background
llm-start:
	@ollama serve &>/dev/null & echo "Ollama started (pid $$!)"
	@sleep 2
	@ollama list

# Stop Ollama daemon
llm-stop:
	@pkill ollama 2>/dev/null && echo "Ollama stopped" || echo "Ollama not running"

# Pull/update the Llama model
llm-pull:
	ollama pull qwen2.5-coder:14b

# Test LLM connection
llm-test:
	@curl -s http://localhost:11434/api/tags | python3 -m json.tool 2>/dev/null || echo "Ollama not running"

# Clean build artifacts
clean:
	cargo clean

# Full rebuild from scratch
rebuild: clean build
