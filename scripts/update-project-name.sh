#!/bin/bash
# Update project name from Mnemosyne to Mnemosyne

echo "📝 Updating project name to Mnemosyne..."

# Update Python files
echo "Updating Python files..."
find . -name "*.py" -type f -exec sed -i '' 's/Mnemosyne/Mnemosyne/g' {} \;

# Update Markdown files
echo "Updating Markdown files..."
find . -name "*.md" -type f -exec sed -i '' 's/Mnemosyne/Mnemosyne/g' {} \;

# Update YAML files
echo "Updating YAML files..."
find . -name "*.yaml" -type f -exec sed -i '' 's/Mnemosyne/Mnemosyne/g' {} \;
find . -name "*.yml" -type f -exec sed -i '' 's/Mnemosyne/Mnemosyne/g' {} \;

# Update shell scripts
echo "Updating shell scripts..."
find . -name "*.sh" -type f -exec sed -i '' 's/Mnemosyne/Mnemosyne/g' {} \;

# Update specific files in docs
echo "Updating documentation..."
sed -i '' 's/Mnemosyne/Mnemosyne/g' docs/mnemosyne-deployment-guide.md 2>/dev/null || true
sed -i '' 's/Mnemosyne/Mnemosyne/g' docs/design_document.md 2>/dev/null || true
sed -i '' 's/Mnemosyne/Mnemosyne/g' CLAUDE.md 2>/dev/null || true

echo "✅ Project name updated to Mnemosyne!"
echo ""
echo "Note: This updated all occurrences of Mnemosyne to Mnemosyne."
echo "If you had any acronyms or constants that should stay uppercase,"
echo "you may need to review and adjust them manually."
