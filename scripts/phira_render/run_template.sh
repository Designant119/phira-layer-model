#!/bin/bash
set -u
ART=$1
export HOME=/home/user/phira-home
APPDIR=/home/user/opt/phira-render
export LD_LIBRARY_PATH="$APPDIR/usr/lib"
export GTK_DATA_PREFIX="$APPDIR"
export GTK_THEME="Adwaita:dark"
export GDK_BACKEND=x11
export XDG_DATA_DIRS="$APPDIR/usr/share:/usr/share:${XDG_DATA_DIRS:-}"
export GSETTINGS_SCHEMA_DIR="$APPDIR/usr/share/glib-2.0/schemas"
export GTK_EXE_PREFIX="$APPDIR/usr"
export GTK_PATH="$APPDIR/usr/lib/x86_64-linux-gnu/gtk-3.0:/usr/lib/x86_64-linux-gnu/gtk-3.0"
export GTK_IM_MODULE_FILE="$APPDIR/usr/lib/x86_64-linux-gnu/gtk-3.0/3.0.0/immodules.cache"
export GDK_PIXBUF_MODULE_FILE="$APPDIR/usr/lib/x86_64-linux-gnu/gdk-pixbuf-2.0/2.10.0/loaders.cache"
export GIO_EXTRA_MODULES="$APPDIR/usr/lib/x86_64-linux-gnu/gio/modules"
export WEBKIT_DISABLE_COMPOSITING_MODE=1
export DISPLAY=:99
export PATH="$ART/bin:$PATH"
PARAMS=$(cat "$ART/RenderParams.json")
OUT_JSON="\"$ART/default.mp4\""
{ printf '%s\n' "$PARAMS"; printf '%s\n' "$OUT_JSON"; } | \
  /home/user/opt/phira-render/usr/bin/phira-render render \
  /home/user/opt/phira-render/usr/lib/phira-render/assets \
  >"$ART/stdout.log" 2>"$ART/stderr.log"
echo "rc=$?"
