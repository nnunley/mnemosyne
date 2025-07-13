#!/bin/bash
# Download Learn X in Y Minutes and Rosetta Code data

set -e

echo "Creating data directories..."
mkdir -p data/raw/learn-x-in-y
mkdir -p data/raw/rosetta-code
mkdir -p data/processed

echo "Downloading Learn X in Y Minutes..."
cd data/raw/learn-x-in-y

# Clone the repository (contains all languages and translations)
if [ ! -d "learnxinyminutes-docs" ]; then
    git clone https://github.com/adambard/learnxinyminutes-docs.git
else
    echo "Learn X in Y already exists, pulling latest..."
    cd learnxinyminutes-docs && git pull && cd ..
fi

echo "Learn X in Y Minutes downloaded successfully!"
echo "Found $(find learnxinyminutes-docs -name "*.html.markdown" | wc -l) tutorial files"

cd ../../..

echo "Setting up Rosetta Code scraper..."
# Rosetta Code requires web scraping due to wiki format
cat > scripts/scrape_rosetta_code.py << 'EOF'
#!/usr/bin/env python3
"""
Scrape Rosetta Code examples with rate limiting and caching.
"""

import json
import time
import requests
from pathlib import Path
from typing import Dict, List, Set
from urllib.parse import quote
import re
from bs4 import BeautifulSoup
from tqdm import tqdm
import concurrent.futures

class RosettaCodeScraper:
    """Scrape programming tasks from Rosetta Code."""

    BASE_URL = "https://rosettacode.org"
    API_URL = f"{BASE_URL}/w/api.php"

    # Languages we're interested in
    TARGET_LANGUAGES = {
        "Python", "JavaScript", "Go", "Rust", "Java", "C", "C++",
        "Haskell", "Ruby", "Swift", "Kotlin", "TypeScript", "PHP",
        "Clojure", "Elixir", "Scala", "Julia", "R", "Perl", "Lua",
        "Dart", "F#", "OCaml", "Scheme", "Racket", "Erlang", "Nim"
    }

    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'CodeDatasetBuilder/1.0 (Educational Purpose)'
        })

    def get_all_tasks(self) -> List[str]:
        """Get list of all programming tasks."""
        print("Fetching all programming tasks...")

        tasks = []
        params = {
            'action': 'query',
            'list': 'categorymembers',
            'cmtitle': 'Category:Programming_Tasks',
            'cmlimit': 500,
            'format': 'json'
        }

        while True:
            response = self.session.get(self.API_URL, params=params)
            data = response.json()

            for page in data['query']['categorymembers']:
                tasks.append(page['title'])

            if 'continue' not in data:
                break

            params.update(data['continue'])
            time.sleep(0.5)  # Rate limiting

        return tasks

    def get_task_implementations(self, task_title: str) -> Dict[str, str]:
        """Get all language implementations for a task."""
        # Check cache first
        cache_file = self.output_dir / f"{self._sanitize_filename(task_title)}.json"
        if cache_file.exists():
            with open(cache_file, 'r') as f:
                return json.load(f)

        implementations = {}

        # Get page content
        params = {
            'action': 'parse',
            'page': task_title,
            'format': 'json',
            'prop': 'text'
        }

        try:
            response = self.session.get(self.API_URL, params=params)
            data = response.json()

            if 'parse' not in data:
                return implementations

            html_content = data['parse']['text']['*']
            soup = BeautifulSoup(html_content, 'html.parser')

            # Find all language sections
            current_language = None
            current_code = []

            for element in soup.find_all(['h2', 'h3', 'pre', 'code']):
                if element.name in ['h2', 'h3']:
                    # Save previous language code
                    if current_language and current_code:
                        lang_name = self._normalize_language_name(current_language)
                        if lang_name in self.TARGET_LANGUAGES:
                            implementations[lang_name.lower()] = '\n'.join(current_code)

                    # Start new language
                    headline = element.find('span', class_='mw-headline')
                    if headline:
                        current_language = headline.text.strip()
                        current_code = []

                elif element.name in ['pre', 'code'] and current_language:
                    # Add code to current language
                    code_text = element.text.strip()
                    if code_text:
                        current_code.append(code_text)

            # Save last language
            if current_language and current_code:
                lang_name = self._normalize_language_name(current_language)
                if lang_name in self.TARGET_LANGUAGES:
                    implementations[lang_name.lower()] = '\n'.join(current_code)

            # Cache the results
            with open(cache_file, 'w') as f:
                json.dump(implementations, f, indent=2)

        except Exception as e:
            print(f"Error processing {task_title}: {e}")

        time.sleep(1)  # Rate limiting
        return implementations

    def _normalize_language_name(self, name: str) -> str:
        """Normalize language names to match our target set."""
        # Remove version numbers and variants
        name = re.sub(r'\s*\(.*?\)', '', name)
        name = re.sub(r'\s*\[.*?\]', '', name)
        name = name.strip()

        # Handle common variations
        mappings = {
            'C++': 'C++',
            'C#': 'C#',
            'F#': 'F#',
            'JavaScript': 'JavaScript',
            'TypeScript': 'TypeScript',
            'Perl 6': 'Raku',
            'Perl 5': 'Perl',
            'Python 3': 'Python',
            'Python 2': 'Python',
        }

        return mappings.get(name, name)

    def _sanitize_filename(self, filename: str) -> str:
        """Sanitize filename for filesystem."""
        return re.sub(r'[^\w\s-]', '', filename).strip().replace(' ', '_')

    def scrape_all_tasks(self, max_workers: int = 5):
        """Scrape all tasks with parallel processing."""
        tasks = self.get_all_tasks()
        print(f"Found {len(tasks)} programming tasks")

        # Process tasks in parallel with rate limiting
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            list(tqdm(
                executor.map(self.get_task_implementations, tasks),
                total=len(tasks),
                desc="Scraping tasks"
            ))

        # Generate summary
        all_implementations = {}
        for cache_file in self.output_dir.glob("*.json"):
            with open(cache_file, 'r') as f:
                task_name = cache_file.stem.replace('_', ' ')
                all_implementations[task_name] = json.load(f)

        # Save summary
        summary = {
            'total_tasks': len(tasks),
            'scraped_tasks': len(all_implementations),
            'languages_found': sorted(list(set(
                lang for task in all_implementations.values()
                for lang in task.keys()
            ))),
            'task_list': sorted(all_implementations.keys())
        }

        with open(self.output_dir.parent / 'rosetta_summary.json', 'w') as f:
            json.dump(summary, f, indent=2)

        print(f"\nScraping complete!")
        print(f"Scraped {len(all_implementations)} tasks")
        print(f"Found {len(summary['languages_found'])} languages")

if __name__ == "__main__":
    output_dir = Path("data/raw/rosetta-code/tasks")
    scraper = RosettaCodeScraper(output_dir)
    scraper.scrape_all_tasks(max_workers=3)  # Be nice to their servers
EOF

chmod +x scripts/scrape_rosetta_code.py

echo "Running Rosetta Code scraper..."
python scripts/scrape_rosetta_code.py

echo "Download complete!"
echo ""
echo "Dataset locations:"
echo "  Learn X in Y: data/raw/learn-x-in-y/learnxinyminutes-docs"
echo "  Rosetta Code: data/raw/rosetta-code/tasks"
echo ""
echo "Next step: Run 'python scripts/build_code_dataset.py' to build the enhanced dataset"
