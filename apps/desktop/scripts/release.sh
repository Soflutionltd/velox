#!/usr/bin/env bash
# Publishes the version of apps/desktop/Cargo.toml on GitHub Releases: an app signed and
# notarized by Apple, the archive and manifest read by the in-app updater, and a disk image.
# Usage: scripts/release.sh "One line shown in the update pop-up"
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
NOTES="${1:?Give the line shown in the update pop-up}"
REPO="Soflutionltd/velox"
IDENTITY="Developer ID Application: Soflution ltd (TB8CC687M3)"
VERSION="$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)"
TAG="v$VERSION"
OUT="target/release/bundle/macos"

[[ -z "$(git status --porcelain)" ]] || { echo "Commit the changes first." >&2; exit 1; }
git fetch --quiet origin
[[ -n "$(git branch -r --contains HEAD 'origin/*')" ]] || { echo "Push the commit first." >&2; exit 1; }
if gh release view "$TAG" --repo "$REPO" >/dev/null 2>&1; then
  echo "$TAG is already published: raise the version in Cargo.toml." >&2
  exit 1
fi

# APPLE_API_KEY, APPLE_API_ISSUER and APPLE_API_KEY_PATH: Tauri notarizes the app with them.
set -a
source "$HOME/.tauri/apple_notary.env"
set +a

is_notarized() { spctl -a -vv "$@" 2>&1 | grep -q 'source=Notarized Developer ID'; }

./scripts/build-app.sh
is_notarized -t exec "$OUT/Velox.app" || { echo "Velox.app is not notarized." >&2; exit 1; }

STAGING="$(mktemp -d)"
trap 'rm -rf "$STAGING"' EXIT
ditto "$OUT/Velox.app" "$STAGING/Velox.app"
ln -s /Applications "$STAGING/Applications"
hdiutil create -volname Velox -srcfolder "$STAGING" -ov -format UDZO "$OUT/Velox.dmg" >/dev/null
codesign --force --timestamp --sign "$IDENTITY" "$OUT/Velox.dmg"
xcrun notarytool submit "$OUT/Velox.dmg" --key "$APPLE_API_KEY_PATH" --key-id "$APPLE_API_KEY" \
  --issuer "$APPLE_API_ISSUER" --wait
xcrun stapler staple "$OUT/Velox.dmg"
is_notarized -t open --context context:primary-signature "$OUT/Velox.dmg" \
  || { echo "Velox.dmg is not notarized." >&2; exit 1; }

python3 - "$VERSION" "$NOTES" "$REPO" "$OUT" <<'PY'
import datetime, json, pathlib, sys

version, notes, repo, out = sys.argv[1:]
folder = pathlib.Path(out)
manifest = {
    "version": version,
    "notes": notes,
    "pub_date": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "platforms": {
        "darwin-aarch64": {
            "signature": (folder / "Velox.app.tar.gz.sig").read_text(),
            "url": f"https://github.com/{repo}/releases/download/v{version}/Velox.app.tar.gz",
        }
    },
}
(folder / "latest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
PY

gh release create "$TAG" --repo "$REPO" --target "$(git rev-parse HEAD)" --title "Velox $VERSION" \
  --notes "$NOTES" "$OUT/Velox.app.tar.gz" "$OUT/Velox.app.tar.gz.sig" "$OUT/latest.json" "$OUT/Velox.dmg"
echo "Published: https://github.com/$REPO/releases/tag/$TAG"
