#!/bin/sh
# FLE Link installer for macOS and Linux (POSIX sh).
#
#   curl -fsSL https://flelink.run/install.sh | sh
#
# What it does: downloads ONE file (the `flelink` program for this machine), checks its SHA-256, checks that it starts,
# puts it in ~/.local/bin, makes sure your shell finds it and tells you how to start. On a machine with a screen it offers
# the desktop app too (macOS: ~/Applications/FLE Link.app, Linux: an AppImage with a menu entry), also checked against its
# SHA-256. No Python, no uv, no git, no sudo; it writes only below your home directory.
set -eu

usage() {
  cat <<'HELP'
FLE Link installer for macOS and Linux

  curl -fsSL https://flelink.run/install.sh | sh                 install
  curl -fsSL https://flelink.run/install.sh | sh -s -- --app     with the desktop app, no question

Options:
  --yes, -y           ask nothing (no desktop app unless --app)
  --app / --no-app    install the desktop app or not, without asking
  --bin-dir DIR       where the program goes (default ~/.local/bin)
  --no-modify-path    do not add the program's folder to your shell profile
  -h, --help          this text

Environment: FLE_BIN_DIR, FLE_REPO (default sirfyyn/flelink), FLE_URL_BASE (default: the latest release),
FLE_NO_MODIFY_PATH=1
HELP
}

REPO="${FLE_REPO:-sirfyyn/flelink}"
BASE="${FLE_URL_BASE:-}"
BIN_DIR="${FLE_BIN_DIR:-$HOME/.local/bin}"
YES=0
APP=ask
MODIFY_PATH=1
[ "${FLE_NO_MODIFY_PATH:-}" = 1 ] && MODIFY_PATH=0

say() { printf '==> %s\n' "$*"; }
note() { printf '    %s\n' "$*"; }
die() { printf '\nerror: %s\n' "$*" >&2; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }

while [ $# -gt 0 ]; do
  case "$1" in
    --yes|-y) YES=1 ;;
    --app) APP=yes ;;
    --no-app) APP=no ;;
    --no-modify-path) MODIFY_PATH=0 ;;
    --bin-dir) shift; BIN_DIR="${1:?--bin-dir needs a folder}" ;;
    --bin-dir=*) BIN_DIR="${1#--bin-dir=}" ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; die "unknown option: $1" ;;
  esac
  shift
done

os="$(uname -s)"; arch="$(uname -m)"
case "$os:$arch" in
  Darwin:arm64)              target="aarch64-apple-darwin" ;;
  Darwin:x86_64)             target="x86_64-apple-darwin" ;;
  Linux:x86_64|Linux:amd64)  target="x86_64-unknown-linux-gnu" ;;
  Linux:aarch64|Linux:arm64) target="aarch64-unknown-linux-gnu" ;;
  MINGW*|MSYS*|CYGWIN*)      die "this is the installer for macOS and Linux. On Windows, run this in PowerShell:
  irm https://flelink.run/install.ps1 | iex" ;;
  *) die "there is no FLE Link build for $os $arch yet (available: macOS arm64 and x64, Linux x64 and arm64, Windows x64)" ;;
esac
# the Linux program needs glibc (every common distribution has it; Alpine and other musl systems do not)
if [ "$os" = Linux ] && { ldd --version 2>&1 | grep -qi musl; }; then
  die "this Linux uses musl (Alpine?), and the FLE Link program needs glibc. Use a glibc distribution, a glibc container
  (for example debian:bookworm-slim), or the Docker image: docker run -p 127.0.0.1:8642:8642 ghcr.io/sirfyyn/flelink"
fi

have curl || die "curl is needed (install it with your package manager, for example: sudo apt install curl)"
have tar || die "tar is needed"
if have sha256sum; then sha() { sha256sum "$1" | cut -d' ' -f1; }
elif have shasum;  then sha() { shasum -a 256 "$1" | cut -d' ' -f1; }
else die "sha256sum or shasum is needed to check the download"; fi

if [ -z "$BASE" ]; then
  # the newest release from the redirect of /releases/latest (no API: its 60 requests an hour per address run out on
  # shared networks), the API only when that gives nothing
  tag="$(curl -fsSLI -o /dev/null -w '%{url_effective}' "https://github.com/$REPO/releases/latest" 2>/dev/null | sed -n 's|.*/releases/tag/\([^/?#]*\).*|\1|p')"
  [ -n "$tag" ] || tag="$(curl -fsSL "https://api.github.com/repos/$REPO/releases/latest" 2>/dev/null | sed -n 's/.*"tag_name": *"\([^"]*\)".*/\1/p' | head -1)"
  [ -n "$tag" ] || die "could not reach GitHub to find the newest release of $REPO (check the internet connection or a proxy)"
  BASE="https://github.com/$REPO/releases/download/$tag"
fi
version="$(printf '%s' "$BASE" | sed -n 's|.*/v\([0-9][^/]*\)$|\1|p')"
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT INT TERM
file="flelink-$target.tar.gz"
say "Downloading $file${version:+ (FLE Link $version)}"
curl -fSL --progress-bar -o "$tmp/$file" "$BASE/$file" || die "download failed: $BASE/$file"
curl -fsSL -o "$tmp/$file.sha256" "$BASE/$file.sha256" || die "checksum file missing: $BASE/$file.sha256"
want="$(cut -d' ' -f1 < "$tmp/$file.sha256")"
got="$(sha "$tmp/$file")"
[ "$want" = "$got" ] || die "checksum mismatch (wanted $want, got $got); nothing was installed"
say "Checksum ok"

tar -xzf "$tmp/$file" -C "$tmp"
[ -f "$tmp/flelink" ] || die "the archive has no 'flelink' program"
chmod 0755 "$tmp/flelink"
# does it start here? A program that cannot start is not installed (an older one, if any, stays as it is)
if ! check="$("$tmp/flelink" --version 2>&1)"; then
  libc="$(ldd --version 2>/dev/null | head -1 || true)"
  die "the program does not start on this machine${libc:+ ($libc)}:
  $(printf '%s' "$check" | head -3)
Nothing was installed. Please report this at https://github.com/$REPO/issues with the lines above."
fi
mkdir -p "$BIN_DIR"
# written beside it, then renamed over it: a running FLE Link keeps its file
cp "$tmp/flelink" "$BIN_DIR/.flelink.new" && mv -f "$BIN_DIR/.flelink.new" "$BIN_DIR/flelink"
say "Installed $BIN_DIR/flelink ($check)"
# the short name `fle`: a link to the same file, unless another program of that name is already there
if [ ! -e "$BIN_DIR/fle" ] || [ -L "$BIN_DIR/fle" ]; then
  ln -sf flelink "$BIN_DIR/fle"; say "Installed $BIN_DIR/fle (short name)"
elif "$BIN_DIR/fle" --version 2>/dev/null | grep -q '^flelink '; then
  ln -sf flelink "$BIN_DIR/fle"   # an older FLE Link copy (`flelink update` writes one): the link again, never stale
fi

# --- the desktop app: the same Studio in a window -------------------------------------------------------------------------
app=""
case "$os:$arch" in
  Darwin:arm64)  app="FLE.Link_aarch64.app.tar.gz" ;;
  Darwin:x86_64) app="FLE.Link_x64.app.tar.gz" ;;
  Linux:x86_64|Linux:amd64) if [ -n "$version" ]; then app="FLE.Link_${version}_amd64.AppImage"; fi ;;
esac
if [ -z "$app" ] && [ "$APP" = yes ]; then
  note "There is no desktop app for $os $arch yet; the Studio runs in the browser: flelink studio"
  APP=no
fi
if [ "$APP" = ask ]; then
  APP=no
  screen=0
  if [ "$os" = Darwin ] || [ -n "${DISPLAY:-}" ] || [ -n "${WAYLAND_DISPLAY:-}" ]; then screen=1; fi
  # the script itself comes through a pipe, so the question goes to the terminal
  if [ -n "$app" ] && [ "$screen" = 1 ] && [ "$YES" = 0 ] && (exec </dev/tty) 2>/dev/null; then
    printf '\nAlso install the desktop app (the Studio in its own window)? [y/N] '
    read -r answer </dev/tty || answer=""
    case "$answer" in y|Y|yes|j|J|ja) APP=yes ;; esac
  fi
fi
if [ "$APP" = yes ]; then
  say "Downloading the desktop app ($app)"
  curl -fsSL -o "$tmp/SHA256SUMS" "$BASE/SHA256SUMS" || die "checksum list missing: $BASE/SHA256SUMS"
  curl -fSL --progress-bar -o "$tmp/$app" "$BASE/$app" || die "download failed: $BASE/$app"
  want="$(grep " $app\$" "$tmp/SHA256SUMS" | cut -d' ' -f1)"
  got="$(sha "$tmp/$app")"
  [ -n "$want" ] && [ "$want" = "$got" ] || die "checksum mismatch for $app; the app was not installed (the program is)"
  say "Checksum ok"
  if [ "$os" = Darwin ]; then
    mkdir -p "$HOME/Applications"
    rm -rf "$HOME/Applications/FLE Link.app"
    tar -xzf "$tmp/$app" -C "$HOME/Applications"
    say "Installed $HOME/Applications/FLE Link.app"
  else
    mkdir -p "$HOME/.local/share/applications"
    install -m 0755 "$tmp/$app" "$BIN_DIR/flelink-app"
    cat > "$HOME/.local/share/applications/flelink.desktop" <<DESKTOP
[Desktop Entry]
Type=Application
Name=FLE Link
Comment=Local models, wired up in one command
Exec=$BIN_DIR/flelink-app
Terminal=false
Categories=Development;Utility;
DESKTOP
    say "Installed $BIN_DIR/flelink-app and a menu entry"
    # an AppImage needs FUSE 2; without it the app does not open and says little about why
    if have ldconfig && ! ldconfig -p 2>/dev/null | grep -q 'libfuse\.so\.2'; then
      note "The app needs libfuse2, which this system does not have yet. Install it once:"
      if have apt-get; then note "  sudo apt install libfuse2      (Ubuntu 24.04 and newer: sudo apt install libfuse2t64)"
      elif have dnf; then note "  sudo dnf install fuse-libs"
      elif have pacman; then note "  sudo pacman -S fuse2"
      elif have zypper; then note "  sudo zypper install libfuse2"
      else note "  (the package is called libfuse2 or fuse2 on most distributions)"; fi
    fi
  fi
fi

# --- the shell finds the program ------------------------------------------------------------------------------------------
# One line in the profile of the shell you use, so every new terminal finds `flelink`. This script runs in a process of
# its own (curl | sh) and cannot change the terminal it was started from: the last lines say what to type there.
on_path=0
case ":$PATH:" in *":$BIN_DIR:"*) on_path=1 ;; esac
profile=""
if [ "$on_path" = 0 ] && [ "$MODIFY_PATH" = 1 ]; then
  shell_name="$(basename "${SHELL:-sh}")"
  case "$shell_name" in
    zsh)  profile="${ZDOTDIR:-$HOME}/.zshrc" ;;
    bash) if [ "$os" = Darwin ]; then profile="$HOME/.bash_profile"; else profile="$HOME/.bashrc"; fi ;;
    fish) profile="${XDG_CONFIG_HOME:-$HOME/.config}/fish/conf.d/flelink.fish" ;;
    *)    profile="$HOME/.profile" ;;
  esac
  if [ "$shell_name" = fish ]; then line="fish_add_path -g \"$BIN_DIR\""
  else line="export PATH=\"$BIN_DIR:\$PATH\""; fi
  if [ -f "$profile" ] && grep -qF "$line" "$profile" 2>/dev/null; then
    :   # already there from an earlier install
  elif mkdir -p "$(dirname "$profile")" 2>/dev/null \
       && printf '\n# FLE Link (added by its installer)\n%s\n' "$line" >> "$profile" 2>/dev/null; then
    say "Added $BIN_DIR to your PATH in $profile"
  else
    profile=""
  fi
fi

printf '\nDone. Start with:\n'
printf '  flelink          the terminal interface (first run sets everything up)\n'
printf '  flelink studio   the browser interface\n'
printf '  flelink system   what this machine can do\n'
if [ "$APP" = yes ]; then printf '  the app          FLE Link in Applications / your app menu\n'; fi
if [ "$on_path" = 0 ]; then
  if [ -n "$profile" ]; then
    printf '\nNew terminals find flelink. In this terminal, run this once first:\n  export PATH="%s:$PATH"\n' "$BIN_DIR"
  else
    printf '\nYour shell does not look in %s yet. Add this line to your shell profile:\n  export PATH="%s:$PATH"\n' "$BIN_DIR" "$BIN_DIR"
  fi
fi
