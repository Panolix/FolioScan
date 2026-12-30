#!/usr/bin/env bash
# Optional per-user Linux desktop install (menu entry + ~/.local/bin symlink).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PREFIX="${PREFIX:-$HOME/.local}"
MODE="install"
SOURCE=""

usage() {
  cat <<'EOF'
Usage: scripts/install_linux.sh [--source DIR] [--prefix DIR] [--uninstall]

  --source DIR   Built folioscan folder (defaults to the newest
                 dist/release/FolioScan-*-Linux-*/FolioScan or
                 dist/FolioScan produced by scripts/build_linux.sh).
  --prefix DIR   Install prefix (default: $HOME/.local).
  --uninstall    Remove the executable, symlink, icon and menu entry while
                 keeping data/ and projects/ untouched.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --source) SOURCE="${2:?--source needs a directory}"; shift 2 ;;
    --prefix) PREFIX="${2:?--prefix needs a directory}"; shift 2 ;;
    --uninstall) MODE="uninstall"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

APP_DIR="$PREFIX/opt/FolioScan"
BIN_LINK="$PREFIX/bin/folioscan"
DESKTOP_DIR="$PREFIX/share/applications"
DESKTOP_FILE="$DESKTOP_DIR/folioscan.desktop"

if [[ "$MODE" == "uninstall" ]]; then
  rm -f "$BIN_LINK" "$DESKTOP_FILE"
  if [[ -d "$APP_DIR" ]]; then
    rm -rf "$APP_DIR/_internal"
    rm -f "$APP_DIR/folioscan" "$APP_DIR/folioscan.png"
    echo "Removed FolioScan from $APP_DIR (data/ and projects/ kept)."
  fi
  if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database "$DESKTOP_DIR" >/dev/null 2>&1 || true
  fi
  exit 0
fi

if [[ -z "$SOURCE" ]]; then
  if compgen -G "dist/release/FolioScan-*-Linux-*/FolioScan/folioscan" >/dev/null; then
    SOURCE="$(ls -d dist/release/FolioScan-*-Linux-*/FolioScan | sort -V | tail -n 1)"
  elif [[ -x "dist/FolioScan/folioscan" ]]; then
    SOURCE="dist/FolioScan"
  fi
fi
if [[ -z "$SOURCE" || ! -x "$SOURCE/folioscan" ]]; then
  echo "No built folioscan found. Run scripts/build_linux.sh first or pass --source DIR." >&2
  exit 1
fi

mkdir -p "$APP_DIR" "$PREFIX/bin" "$DESKTOP_DIR"
cp -a "$SOURCE/folioscan" "$APP_DIR/"
if [[ -d "$SOURCE/_internal" ]]; then
  rm -rf "$APP_DIR/_internal"
  cp -a "$SOURCE/_internal" "$APP_DIR/"
fi
if [[ -f "$SOURCE/folioscan.png" ]]; then
  cp -a "$SOURCE/folioscan.png" "$APP_DIR/folioscan.png"
elif [[ -f "assets/FolioScan.png" ]]; then
  cp -a "assets/FolioScan.png" "$APP_DIR/folioscan.png"
fi
for doc in LICENSE NOTICE COMMERCIAL.md CLA.md THIRD_PARTY_LICENSES.md; do
  if [[ -f "$ROOT/$doc" ]]; then
    cp -a "$ROOT/$doc" "$APP_DIR/"
  fi
done
if [[ -f "$ROOT/packaging/qt-linux-notice.txt" ]]; then
  cp -a "$ROOT/packaging/qt-linux-notice.txt" "$APP_DIR/"
fi
if [[ -f "$ROOT/packaging/licenses/LGPL-3.0.txt" ]]; then
  mkdir -p "$APP_DIR/licenses"
  cp -a "$ROOT/packaging/licenses/LGPL-3.0.txt" "$APP_DIR/licenses/"
fi

ln -sf "$APP_DIR/folioscan" "$BIN_LINK"

cat > "$DESKTOP_FILE" <<EOF
[Desktop Entry]
Type=Application
Name=FolioScan
Comment=Turn camera photos of textbook pages into searchable PDFs
Exec=$APP_DIR/folioscan
Icon=$APP_DIR/folioscan.png
Terminal=false
Categories=Office;Graphics;Scanning;
StartupNotify=true
EOF

if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database "$DESKTOP_DIR" >/dev/null 2>&1 || true
fi

echo "Installed FolioScan to $APP_DIR"
echo "Launcher: $BIN_LINK (menu entry: $DESKTOP_FILE)"
echo "Books and settings stay in $APP_DIR/data and $APP_DIR/projects."
if [[ ":$PATH:" != *":$PREFIX/bin:"* ]]; then
  echo "Add $PREFIX/bin to PATH to launch 'folioscan' from a terminal."
fi
