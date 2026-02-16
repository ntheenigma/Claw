#!/usr/bin/env bash
set -e

echo "========================================="
echo "  CLAW - Polymarket Trading Terminal"
echo "  VPS Setup (Contabo / Ubuntu / Debian)"
echo "========================================="
echo ""

# Colors
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

step() { echo -e "${GREEN}[+]${NC} $1"; }
warn() { echo -e "${YELLOW}[!]${NC} $1"; }
fail() { echo -e "${RED}[x]${NC} $1"; exit 1; }

# 1. System packages
step "Installing system dependencies..."
if command -v apt-get &>/dev/null; then
    sudo apt-get update -qq
    sudo apt-get install -y -qq build-essential pkg-config libssl-dev curl git >/dev/null 2>&1
elif command -v yum &>/dev/null; then
    sudo yum groupinstall -y "Development Tools" >/dev/null 2>&1
    sudo yum install -y openssl-devel curl git >/dev/null 2>&1
elif command -v dnf &>/dev/null; then
    sudo dnf groupinstall -y "Development Tools" >/dev/null 2>&1
    sudo dnf install -y openssl-devel curl git >/dev/null 2>&1
else
    warn "Unknown package manager. Make sure you have: gcc, make, pkg-config, openssl-dev, curl, git"
fi
echo "  Done."

# 2. Rust
if command -v rustc &>/dev/null; then
    step "Rust already installed: $(rustc --version)"
else
    step "Installing Rust..."
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
    source "$HOME/.cargo/env"
    step "Rust installed: $(rustc --version)"
fi

# Make sure cargo is on PATH for this session
export PATH="$HOME/.cargo/bin:$PATH"

# 3. Ollama (local LLM server)
if command -v ollama &>/dev/null; then
    step "Ollama already installed: $(ollama --version 2>/dev/null || echo 'installed')"
else
    step "Installing Ollama..."
    curl -fsSL https://ollama.com/install.sh | sh
    step "Ollama installed."
fi

# Start Ollama daemon if not running
if ! curl -s http://localhost:11434/api/tags &>/dev/null; then
    step "Starting Ollama daemon..."
    ollama serve &>/dev/null &
    sleep 3
fi

# Pull Llama 3.2 1B if not already present
if ollama list 2>/dev/null | grep -q "qwen2.5-coder:14b"; then
    step "Llama 3.2 1B model already pulled."
else
    step "Pulling Llama 3.2 1B model (~770MB)..."
    ollama pull qwen2.5-coder:14b
    step "Model ready."
fi

# 4. Build Claw
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

step "Building Claw (release mode)..."
echo "  This takes 2-3 minutes on first build..."
cargo build --release 2>&1

BINARY="$SCRIPT_DIR/target/release/claw"
if [ -f "$BINARY" ]; then
    step "Build successful!"
    echo ""
    echo "  Binary: $BINARY"
    echo "  Size:   $(du -h "$BINARY" | cut -f1)"
    echo ""
else
    fail "Build failed. Check errors above."
fi

# 5. Add alias to shell profile
SHELL_RC="$HOME/.bashrc"
if [ -n "$ZSH_VERSION" ] || [ "$SHELL" = "$(which zsh 2>/dev/null)" ]; then
    SHELL_RC="$HOME/.zshrc"
fi

if ! grep -q "alias claw=" "$SHELL_RC" 2>/dev/null; then
    step "Adding 'claw' alias to $SHELL_RC..."
    echo "" >> "$SHELL_RC"
    echo "# Claw - Polymarket Trading Terminal" >> "$SHELL_RC"
    echo "alias claw='$BINARY'" >> "$SHELL_RC"
    echo "alias claw-headless='CLAW_HEADLESS=true $BINARY'" >> "$SHELL_RC"
    echo "  Added aliases: 'claw' and 'claw-headless'"
else
    step "'claw' alias already exists in $SHELL_RC"
fi

echo ""
echo "========================================="
echo -e "  ${GREEN}Setup complete!${NC}"
echo "========================================="
echo ""
echo "  Run now:        ./run.sh"
echo "  Or:             $BINARY"
echo "  After reload:   claw"
echo ""
echo "  Headless JSON:  ./run.sh --headless"
echo "  Or:             claw-headless"
echo ""
echo "  LLM model:      ollama run qwen2.5-coder:14b"
echo "  Reload shell:   source $SHELL_RC"
echo ""
