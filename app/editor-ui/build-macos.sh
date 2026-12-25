#!/usr/bin/env bash
set -euo pipefail
umask 077

if [[ "$(uname -s)" != Darwin ]]; then
    printf '%s\n' '编辑器界面预览需要 macOS。' >&2
    exit 1
fi

here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
state="${LAYERLIGHT_HOME:-"$HOME/Library/Application Support/Layerlight Workbench"}"
install=false
if [[ "${1:-}" == --install ]]; then
    install=true
    shift
fi
if (( $# != 0 )); then
    printf '%s\n' '用法 bash app/editor-ui/build-macos.sh [--install]' >&2
    exit 2
fi

version=0.23.1
revision=45066c48292e92229ada3459a83453439514c83d
toolchain=1.95.0
i18n_revision=e02939ef009218e81c44e8ec001fbb7603461de4
fonts_revision=b076417b5880bd4154bd22f00695b1d28c6bea83

if ! command -v cargo >/dev/null || ! cargo +"$toolchain" --version >/dev/null; then
    printf '需要 Rust %s。请运行 rustup toolchain install %s --profile minimal\n' "$toolchain" "$toolchain" >&2
    exit 1
fi
mkdir -p -- "$state"
state="$(cd -- "$state" && pwd -P)"
edition="$state/Editor Preview"

destination_dir="$edition"
if [[ "$install" == true ]]; then
    destination_dir=/Applications
fi
destination="$destination_dir/P一下.app"
check_destination() {
    if [[ -e "$destination" || -L "$destination" ]]; then
        local current_id
        current_id="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleIdentifier' "$destination/Contents/Info.plist" 2>/dev/null || true)"
        if [[ -L "$destination" || "$current_id" != local.pyixia.editor.preview ]]; then
            printf '已有其他应用占用 %s\n' "$destination" >&2
            return 1
        fi
    fi
}
check_destination

staging=
scratch=
cleanup() {
    if [[ -n "$staging" ]]; then rm -rf -- "$staging"; fi
    if [[ -n "$scratch" ]]; then rm -rf -- "$scratch"; fi
}
trap cleanup EXIT

if [[ -n "${PYIXIA_EDITOR_BUILD_DIR:-}" ]]; then
    mkdir -p -- "$PYIXIA_EDITOR_BUILD_DIR"
    build="$(cd -- "$PYIXIA_EDITOR_BUILD_DIR" && pwd)"
else
    scratch="$(mktemp -d "${TMPDIR:-/tmp}/pyixia-editor-ui.XXXXXX")"
    build="$scratch"
fi

archive() {
    local repo="$1" pin="$2" name="$3" expected="$4"
    local file="$build/$name.tar.gz"
    if [[ ! -f "$file" ]]; then
        curl --fail --location --show-error --retry 2 \
            "https://codeload.github.com/storytold/$repo/tar.gz/$pin" -o "$file.download"
        mv -- "$file.download" "$file"
    fi
    local actual
    actual="$(shasum -a 256 "$file" | awk '{print $1}')"
    if [[ "$actual" != "$expected" ]]; then
        printf '源码归档 SHA-256 校验失败 %s\n' "$file" >&2
        return 1
    fi
    if [[ ! -d "$build/$repo-$pin" ]]; then
        tar -xzf "$file" -C "$build"
    fi
    if [[ -n "$scratch" ]]; then
        rm -f -- "$file"
    fi
}

archive photocraft "$revision" source 77adae07cb30939347b23a15c64e31a0f336ac065a0b82cade5e16d5ed451938
archive craft-i18n "$i18n_revision" translations 0bd1481c0de61d0e31dd2dd9f955135e573f8ebdbb04a87f4567125674b350bd
archive craft-fonts "$fonts_revision" fonts 35eadfeb7e4217a933f24b73a3d190b90fed81e6c933266f092c161746c0a9eb

source_dir="$build/photocraft-$revision"
patch_file="$here/photocraft-$version.patch"
cd -- "$source_dir"
if ! git apply --reverse --check "$patch_file" 2>/dev/null; then
    git apply "$patch_file"
fi
brand_icon="$source_dir/assets/app-icon/pyixia-mark.png"
if [[ ! -f "$brand_icon" || "$here/Pyixia.icns" -nt "$brand_icon" ]]; then
    sips -s format png -Z 128 "$here/Pyixia.icns" --out "$brand_icon" >/dev/null
fi

export CRAFT_I18N_DIR="$build/craft-i18n-$i18n_revision"
export CRAFT_FONTS_DIR="$build/craft-fonts-$fonts_revision"
export CRAFT_FONTS_REQUIRED=1
export MACOSX_DEPLOYMENT_TARGET=11.0
export PHOTOCRAFT_BUILD_SHA="$revision"
export CARGO_TARGET_DIR="$build/target"
export CARGO_INCREMENTAL=0
export CARGO_PROFILE_RELEASE_DEBUG=0
export CARGO_PROFILE_RELEASE_LTO=false
export CARGO_PROFILE_RELEASE_OPT_LEVEL=2
export CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8
export CARGO_PROFILE_RELEASE_STRIP=symbols
export CARGO_NET_GIT_FETCH_WITH_CLI=true
cargo +"$toolchain" build --locked --release --jobs 4 -p photocraft --features heif -p photocraft-cli

mkdir -p -- "$edition"
staging="$(mktemp -d "$destination_dir/.pyixia-build.XXXXXX")"
bundle="$staging/P一下.app"
mkdir -p "$bundle/Contents/MacOS" "$bundle/Contents/Resources/bin" "$bundle/Contents/Resources/Licenses"
install -m755 "$CARGO_TARGET_DIR/release/photocraft" "$bundle/Contents/MacOS/photocraft"
install -m755 "$CARGO_TARGET_DIR/release/photocraft-cli" "$bundle/Contents/MacOS/photocraft-cli"
cat > "$bundle/Contents/Resources/bin/pyixia-mcp" <<'SH'
#!/usr/bin/env bash
set -euo pipefail
bin_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
res_dir="$(cd -- "$bin_dir/.." && pwd)"
macos_dir="$(cd -- "$res_dir/../MacOS" && pwd)"
export PYTHONPATH="$res_dir${PYTHONPATH:+:$PYTHONPATH}"
export LAYERLIGHT_CLI="$macos_dir/photocraft-cli"
py="${PYIXIA_PYTHON:-}"
if [[ -z "$py" ]]; then
    for cand in /opt/homebrew/bin/python3 /usr/local/bin/python3 /opt/anaconda3/bin/python3 "$HOME/anaconda3/bin/python3" "$HOME/miniconda3/bin/python3" /usr/bin/python3; do
        if [[ -x "$cand" ]]; then py="$cand"; break; fi
    done
fi
exec "${py:-python3}" -m agent mcp "$@"
SH
chmod 755 "$bundle/Contents/Resources/bin/pyixia-mcp"

repo_root="$(cd -- "$here/../.." && pwd)"
cp -R "$repo_root/agent" "$bundle/Contents/Resources/agent"
mkdir -p "$bundle/Contents/Resources/tools" "$bundle/Contents/Resources/app/profile" "$bundle/Contents/Resources/docs"
cp -- "$repo_root/tools/"*.py "$repo_root/tools/batch_recipe.json" "$bundle/Contents/Resources/tools/"
cp -- "$repo_root/app/profile/"*.json "$bundle/Contents/Resources/app/profile/"
cp -- "$repo_root/docs/photoshop-coverage.csv" "$bundle/Contents/Resources/docs/"
find "$bundle/Contents/Resources" -name '__pycache__' -type d -prune -exec rm -rf {} +

cp -- "$here/Info.plist" "$bundle/Contents/Info.plist"
plutil -insert LSEnvironment -xml '<dict/>' "$bundle/Contents/Info.plist"
plutil -insert LSEnvironment.PHOTOCRAFT_CONFIG_DIR -string "$state/profiles/$version-ui" "$bundle/Contents/Info.plist"
cp -- "$here/Pyixia.icns" "$bundle/Contents/Resources/Pyixia.icns"
cp -- "$source_dir"/{LICENSE-MIT,LICENSE-APACHE,NOTICE,ATTRIBUTION.md} "$bundle/Contents/Resources/Licenses/"
find "$CRAFT_FONTS_DIR" -name 'OFL*.txt' -exec cp -n {} "$bundle/Contents/Resources/Licenses/" \;
plutil -lint "$bundle/Contents/Info.plist"
codesign --force --sign - "$bundle/Contents/MacOS/photocraft-cli"
codesign --force --sign - "$bundle"
codesign --verify --deep --strict "$bundle"

LAYERLIGHT_HOME="$state" PYIXIA_PREVIEW_APP="$bundle" bash "$here/../P一下.command" --preview-ui --version
check_destination
if [[ -e "$destination" ]]; then
    if [[ "$install" == true ]]; then
        previous="$edition/P一下（上次安装-$(date +%Y%m%d-%H%M%S)-$$）.app-backup"
    elif [[ -e "$edition/P一下（上次构建）.app" ]]; then
        previous="$edition/P一下（$(date +%Y%m%d-%H%M%S)-$$）.app"
    else
        previous="$edition/P一下（上次构建）.app"
    fi
    mv -- "$destination" "$previous"
    if ! mv -- "$bundle" "$destination"; then
        mv -- "$previous" "$destination"
        exit 1
    fi
    printf '上一版预览保留在 %s\n' "$previous"
else
    mv -- "$bundle" "$destination"
fi
printf '编辑器预览已构建 %s\n' "$destination"
