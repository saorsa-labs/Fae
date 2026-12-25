#!/bin/bash
# Builds build/Fae.app, a menu bar app with fae-ui and fae in it, signed ad hoc for this Mac.
#
#   scripts/bundle.sh
#
# FAE=PATH/TO/fae takes that fae instead of building one. Installs nothing.
set -euo pipefail
cd "$(dirname "$0")/.."

fail() { echo "bundle: $*" >&2; exit 1; }

fae=${FAE:-}
if [ -z "$fae" ]; then
    cargo build --release --locked -p fae-cli --manifest-path ../../Cargo.toml
    fae=${CARGO_TARGET_DIR:-../../target}/release/fae
fi
[ -x "$fae" ] || fail "not executable: '$fae'"
version=$(sed -n 's/^version = "\(.*\)"$/\1/p' ../../Cargo.toml | head -1)
[ -n "$version" ] || fail "no version in Cargo.toml"

app=build/Fae.app
new=build/bundle.new
rm -rf "$new"
mkdir -p "$new/Contents/MacOS"
blood build fae_ui.main -o "$new/Contents/MacOS/fae-ui"
cp "$fae" "$new/Contents/MacOS/fae"
cat >"$new/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key><string>en</string>
    <key>CFBundleDisplayName</key><string>Fae</string>
    <key>CFBundleExecutable</key><string>fae-ui</string>
    <key>CFBundleIdentifier</key><string>com.saorsalabs.fae</string>
    <key>CFBundleInfoDictionaryVersion</key><string>6.0</string>
    <key>CFBundleName</key><string>Fae</string>
    <key>CFBundlePackageType</key><string>APPL</string>
    <key>CFBundleShortVersionString</key><string>$version</string>
    <key>CFBundleVersion</key><string>$version</string>
    <key>LSMinimumSystemVersion</key><string>15.0</string>
    <key>LSUIElement</key><true/>
    <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
PLIST
plutil -lint -s "$new/Contents/Info.plist"

# Read into variables: with pipefail, a grep that stops early would make its producer fail.
for program in fae-ui fae; do
    path=$new/Contents/MacOS/$program
    symbols=$(nm "$path")
    if grep -q fae_ui_probe <<<"$symbols"; then fail "$program contains the self-check"; fi
    # Only the indented lines name libraries. The first one is the path of the program itself.
    libraries=$(otool -L "$path" | grep -E '^[[:space:]]') || fail "cannot tell what $program links to"
    if grep -Ei 'WebKit|JavaScriptCore|Audio|AVF|Speech|CoreML|CFNetwork|Network\.framework' <<<"$libraries"; then
        fail "$program links the above"
    fi
    if grep -Ev '^[[:space:]]+(/usr/lib/|/System/Library/)' <<<"$libraries"; then
        fail "$program needs the above, which other places do not have"
    fi
done

# Inside out: the signature of the app covers that of fae.
codesign --force --sign - --identifier com.saorsalabs.fae.cli "$new/Contents/MacOS/fae"
codesign --force --sign - "$new"
codesign --verify --deep --strict "$new"

# The old app goes only once the new one is in its place.
old=build/bundle.old
rm -rf "$old"
if [ -e "$app" ] || [ -L "$app" ]; then mv "$app" "$old"; fi
if ! mv "$new" "$app"; then
    if [ -e "$old" ] || [ -L "$old" ]; then mv "$old" "$app"; fi
    fail "could not put the new app in place"
fi
rm -rf "$old"
echo "built $PWD/$app"
