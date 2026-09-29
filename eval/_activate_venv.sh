# ================================================================
#  Helper: activate the venv created by setup_brev.sh
#  Other scripts source this file so they always run inside the venv.
#  Usage from another script:
#       source "$(dirname "${BASH_SOURCE[0]}")/_activate_venv.sh"
# ================================================================

_EVAL_ROOT="$( cd "$( dirname "${BASH_SOURCE[0]}" )/.." && pwd )"
_VENV_DIR="$_EVAL_ROOT/.venv"

if [ ! -d "$_VENV_DIR" ]; then
    echo "❌ ERROR: venv not found at $_VENV_DIR"
    echo "   Run setup first:  bash $_EVAL_ROOT/scripts/setup_brev.sh"
    exit 1
fi

# shellcheck source=/dev/null
source "$_VENV_DIR/bin/activate"
echo "🐍 venv activated: $(which python3)"
