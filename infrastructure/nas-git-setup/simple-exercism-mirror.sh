#!/bin/bash
# Simplified Exercism mirroring script

set -e

# Configuration
NAS_HOST="as6604t-b9cb.local"
GITEA_BASE_URL="http://${NAS_HOST}:3000"
WORK_DIR="/tmp/exercism-simple"

# 10 key languages for diverse training
LANGUAGES="rust c java python javascript go haskell clojure julia csharp"

echo "🚀 Simplified Exercism Dataset Mirroring"
echo "========================================"
echo ""

# Setup work directory
echo "🔧 Setting up work environment..."
rm -rf "${WORK_DIR}"
mkdir -p "${WORK_DIR}"
cd "${WORK_DIR}"

echo "📥 Downloading Exercism language tracks..."

# Download each language track
for lang in $LANGUAGES; do
    echo ""
    echo "🔄 Processing ${lang}..."

    # Clone from exercism GitHub
    repo_url="https://github.com/exercism/${lang}"
    if git clone --depth 1 "${repo_url}" "${lang}" 2>/dev/null; then
        echo "   ✅ Downloaded ${lang} track"

        # Count exercises for stats
        exercises_dir="${lang}/exercises"
        if [ -d "${exercises_dir}" ]; then
            exercise_count=$(find "${exercises_dir}" -maxdepth 1 -type d | wc -l)
            echo "   📊 Found ${exercise_count} exercises"
        fi
    else
        echo "   ❌ Failed to download ${lang}"
    fi
done

echo ""
echo "📊 Download Summary"
echo "=================="
total_size=$(du -sh . | cut -f1)
echo "Total size: ${total_size}"
echo "Languages downloaded: $(ls -1 | wc -l)"

echo ""
echo "🎯 Next Steps:"
echo "1. Visit http://${NAS_HOST}:3000 and create admin user"
echo "2. Create 'exercism' organization"
echo "3. Upload these repositories to Gitea"
echo ""
echo "Data ready at: ${WORK_DIR}"

# Keep the data for manual upload
echo "📁 Exercism data downloaded to ${WORK_DIR}"
echo "Use 'rm -rf ${WORK_DIR}' to cleanup when done"
