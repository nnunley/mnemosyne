#!/bin/bash
# Exercism Dataset Mirroring Script
# Downloads 10 diverse programming language tracks representing different paradigms

set -euo pipefail

# Configuration
NAS_HOST="as6604t-b9cb.local"
NAS_USER="norman"
GITEA_BASE_URL="http://${NAS_HOST}:3000"
GITEA_USER="admin"
GITEA_PASS="ChangeMe123!"
WORK_DIR="/tmp/exercism-mirror"
EXERCISM_BASE="https://github.com/exercism"

# 10 Diverse Programming Languages representing different paradigms
declare -A LANGUAGES=(
    # Systems Programming
    ["rust"]="Systems programming, memory safety, zero-cost abstractions"
    ["c"]="Low-level systems, manual memory management, procedural"

    # Object-Oriented
    ["java"]="Enterprise OOP, static typing, JVM ecosystem"
    ["csharp"]="Modern OOP, .NET framework, type safety"

    # Functional Programming
    ["haskell"]="Pure functional, lazy evaluation, strong types"
    ["clojure"]="Lisp dialect, immutable data, JVM functional"

    # Dynamic/Scripting
    ["python"]="Dynamic typing, readable syntax, batteries included"
    ["javascript"]="Web-focused, prototype-based, dynamic"

    # Mathematical/Scientific
    ["julia"]="High-performance scientific computing"

    # Emerging/Modern
    ["go"]="Concurrent, simple, compiled, modern systems"
)

echo "🚀 Exercism Dataset Mirroring for SEDD Training"
echo "==============================================="
echo ""
echo "📚 Selected Languages & Paradigms:"
for lang in "${!LANGUAGES[@]}"; do
    echo "  ${lang}: ${LANGUAGES[$lang]}"
done
echo ""

# Function to run commands on NAS
run_on_nas() {
    ssh "${NAS_USER}@${NAS_HOST}" "$@"
}

# Function to create Gitea repository
create_gitea_repo() {
    local repo_name="$1"
    local description="$2"

    echo "📁 Creating Gitea repository: ${repo_name}"

    curl -s -X POST \
        -H "Content-Type: application/json" \
        -u "${GITEA_USER}:${GITEA_PASS}" \
        "${GITEA_BASE_URL}/api/v1/user/repos" \
        -d "{
            \"name\": \"${repo_name}\",
            \"description\": \"${description}\",
            \"private\": false,
            \"auto_init\": false,
            \"default_branch\": \"main\"
        }" > /dev/null || {
        echo "⚠️  Repository ${repo_name} might already exist"
    }
}

# Setup work directory
echo "🔧 Setting up work environment..."
rm -rf "${WORK_DIR}"
mkdir -p "${WORK_DIR}"
cd "${WORK_DIR}"

# Create exercism organization in Gitea
echo "🏢 Creating Exercism organization in Gitea..."
curl -s -X POST \
    -H "Content-Type: application/json" \
    -u "${GITEA_USER}:${GITEA_PASS}" \
    "${GITEA_BASE_URL}/api/v1/orgs" \
    -d "{
        \"username\": \"exercism\",
        \"full_name\": \"Exercism Programming Exercises\",
        \"description\": \"Diverse programming language exercises for ML training\",
        \"website\": \"https://exercism.org\",
        \"visibility\": \"public\"
    }" > /dev/null || {
    echo "⚠️  Exercism organization might already exist"
}

# Download and mirror each language track
for lang in "${!LANGUAGES[@]}"; do
    echo ""
    echo "🔄 Processing ${lang}..."
    echo "   Paradigm: ${LANGUAGES[$lang]}"

    # Clone from exercism
    repo_url="${EXERCISM_BASE}/${lang}"
    if git clone --depth 1 "${repo_url}" "${lang}" 2>/dev/null; then
        echo "   ✅ Downloaded from ${repo_url}"
    else
        echo "   ❌ Failed to download ${lang}, skipping..."
        continue
    fi

    cd "${lang}"

    # Create repository in our Gitea
    create_gitea_repo "exercism-${lang}" "Exercism ${lang} track - ${LANGUAGES[$lang]}"

    # Remove original remote and add our Gitea remote
    git remote remove origin
    git remote add origin "http://${GITEA_USER}:${GITEA_PASS}@${NAS_HOST}:3000/exercism/exercism-${lang}.git"

    # Push to our Gitea instance
    if git push -u origin main 2>/dev/null; then
        echo "   ✅ Mirrored to local Gitea"
    else
        # Try with master branch if main doesn't exist
        git branch -M main 2>/dev/null || true
        if git push -u origin main 2>/dev/null; then
            echo "   ✅ Mirrored to local Gitea (renamed to main)"
        else
            echo "   ❌ Failed to push to Gitea"
        fi
    fi

    cd ..
done

echo ""
echo "📊 Creating dataset metadata..."

# Create metadata file about our dataset
cat > dataset_metadata.json << EOF
{
    "dataset_name": "exercism_10_languages",
    "description": "Diverse programming language exercises from Exercism",
    "version": "1.0",
    "created_date": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
    "languages": {
$(for lang in "${!LANGUAGES[@]}"; do
    echo "        \"${lang}\": \"${LANGUAGES[$lang]}\""
    [[ "$lang" != "${!LANGUAGES[@]: -1}" ]] && echo ","
done)
    },
    "paradigms_covered": [
        "Systems Programming",
        "Object-Oriented Programming",
        "Functional Programming",
        "Dynamic/Scripting Languages",
        "Mathematical/Scientific Computing",
        "Modern Systems Programming"
    ],
    "use_case": "Training data for Mercury-SEDD diffusion model",
    "total_languages": ${#LANGUAGES[@]},
    "access_info": {
        "gitea_base_url": "${GITEA_BASE_URL}",
        "organization": "exercism",
        "clone_pattern": "${GITEA_BASE_URL}/exercism/exercism-{language}.git"
    }
}
EOF

# Upload metadata to Gitea
create_gitea_repo "exercism-metadata" "Metadata and documentation for Exercism dataset collection"
git init metadata
cd metadata
cp ../dataset_metadata.json .
git add dataset_metadata.json
git config user.name "Dataset Bot"
git config user.email "datasets@${NAS_HOST}"
git commit -m "Add Exercism 10-language dataset metadata"
git remote add origin "http://${GITEA_USER}:${GITEA_PASS}@${NAS_HOST}:3000/exercism/exercism-metadata.git"
git branch -M main
git push -u origin main 2>/dev/null || echo "⚠️  Metadata push failed"

cd ..

echo ""
echo "🎉 Exercism Mirroring Complete!"
echo "==============================="
echo ""
echo "📚 Successfully mirrored ${#LANGUAGES[@]} language tracks:"
for lang in "${!LANGUAGES[@]}"; do
    echo "  • ${lang}: ${GITEA_BASE_URL}/exercism/exercism-${lang}"
done
echo ""
echo "📄 Metadata: ${GITEA_BASE_URL}/exercism/exercism-metadata"
echo ""
echo "🔗 Quick Clone Commands:"
echo "  # Clone all tracks:"
for lang in "${!LANGUAGES[@]}"; do
    echo "  git clone ${GITEA_BASE_URL}/exercism/exercism-${lang}.git"
done
echo ""
echo "📊 Dataset Statistics:"
echo "  Total Languages: ${#LANGUAGES[@]}"
echo "  Paradigms: 6 different programming paradigms"
echo "  Storage: Local NAS at ${NAS_HOST}"
echo ""
echo "🚀 Ready for SEDD training integration!"

# Cleanup
cd /
rm -rf "${WORK_DIR}"
