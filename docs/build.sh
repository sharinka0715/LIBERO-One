#!/usr/bin/env bash
# Build the documentation site for both languages.
#
#   bash docs/build.sh            # build into docs/_build/html/{en,zh-cn}
#   bash docs/build.sh --serve    # build, then serve on 127.0.0.1:8000
#
# Install the build dependencies first:
#   pip install -r docs/requirements.txt
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${LIBERO_ONE_DOC_OUT:-$HERE/_build/html}"
VERSION="${LIBERO_ONE_DOC_VERSION:-latest}"

command -v sphinx-build >/dev/null 2>&1 || {
  echo "sphinx-build not found. Install the docs dependencies first:"
  echo "    pip install -r docs/requirements.txt"
  exit 1
}

# Only replace the known build subtrees (never rm -rf an arbitrary custom OUT)
if [ -z "$OUT" ] || [ "$OUT" = "/" ]; then
  echo "ERROR: unsafe LIBERO_ONE_DOC_OUT=$OUT" >&2
  exit 1
fi
mkdir -p "$OUT"
rm -rf "$OUT/en/$VERSION" "$OUT/zh-cn/$VERSION"

# English: docs/ is both the source and the config directory. The Chinese tree
# is excluded there (see exclude_patterns in conf.py).
echo "[1/2] building English -> $OUT/en/$VERSION"
LIBERO_ONE_DOC_LANG=en LIBERO_ONE_DOC_VERSION="$VERSION" \
  sphinx-build -b html -W --keep-going -q "$HERE" "$OUT/en/$VERSION"

# Chinese: docs/zh is the source, docs/ stays the config directory so both
# languages share one conf.py, one stylesheet and one set of templates.
echo "[2/2] building Chinese -> $OUT/zh-cn/$VERSION"
LIBERO_ONE_DOC_LANG=zh_CN LIBERO_ONE_DOC_VERSION="$VERSION" \
  sphinx-build -b html -W --keep-going -q -c "$HERE" "$HERE/zh" "$OUT/zh-cn/$VERSION"

# Land on English when someone opens the site root (proxy-prefix safe).
cat > "$OUT/index.html" <<HTML
<!doctype html>
<meta charset="utf-8">
<title>LIBERO-One documentation</title>
<script>
(function () {
  var p = window.location.pathname;
  if (!p.endsWith("/") && !p.endsWith("/index.html")) {
    window.location.replace(p + "/" + window.location.search + window.location.hash);
    return;
  }
  window.location.replace("en/$VERSION/index.html");
})();
</script>
<noscript><meta http-equiv="refresh" content="0; url=en/$VERSION/index.html"></noscript>
<p><a href="en/$VERSION/index.html">English</a> | <a href="zh-cn/$VERSION/index.html">中文</a></p>
HTML
cp "$HERE/switcher.json" "$OUT/switcher.json" 2>/dev/null || true
# Disable Jekyll on GitHub Pages so Sphinx's _static/ directory is served.
touch "$OUT/.nojekyll"

echo "done: $OUT"
echo "  English: $OUT/en/$VERSION/index.html"
echo "  Chinese: $OUT/zh-cn/$VERSION/index.html"

if [ "${1:-}" = "--serve" ]; then
  echo "serving on http://127.0.0.1:8000/ (Ctrl-C to stop)"
  ( cd "$OUT" && python -m http.server 8000 --bind 127.0.0.1 )
fi
