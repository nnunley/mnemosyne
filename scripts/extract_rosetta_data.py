#!/usr/bin/env python3
"""
Rosetta Code Dataset Extractor for Cross-Language Learning

This script extracts programming problems and their solutions from Rosetta Code
(https://rosettacode.org/) to create high-quality cross-language translation pairs
for training diffusion models on code translation tasks.

Key features:
- Uses MediaWiki API for efficient content extraction
- Focuses on problems with solutions in 10+ languages
- Creates cross-language translation pairs (Python->Go, Java->Rust, etc.)
- Handles rate limiting and caching
- Structures data for cross-language learning
- Uploads to S3 with proper GNU FDL 1.3 attribution
- Perfect for "translate this Python code to Go" type tasks

GNU Free Documentation License 1.3 Compliance:
All content extracted from Rosetta Code is licensed under GNU FDL 1.3.
This script preserves attribution and license information.
"""

import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
from urllib.parse import quote, unquote

import boto3
import requests
from bs4 import BeautifulSoup
from tqdm import tqdm


class RosettaCodeExtractor:
    """Extracts programming problems and solutions from Rosetta Code."""

    def __init__(self, rate_limit_delay: float = 1.0):
        self.base_url = "https://rosettacode.org"
        self.api_url = f"{self.base_url}/mw/api.php"
        self.rate_limit_delay = rate_limit_delay
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": "RosettaCodeExtractor/1.0 (Educational Research; contact: admin@example.com)"
            }
        )

        # Priority languages for cross-language learning
        self.priority_languages = {
            "Python",
            "JavaScript",
            "Java",
            "C++",
            "Go",
            "Rust",
            "C#",
            "Swift",
            "Kotlin",
            "Haskell",
            "Clojure",
            "TypeScript",
            "C",
            "Ruby",
            "PHP",
            "Scala",
            "Perl",
            "Lua",
            "OCaml",
        }

        # Language file extensions for proper formatting
        self.language_extensions = {
            "Python": "py",
            "JavaScript": "js",
            "Java": "java",
            "C++": "cpp",
            "Go": "go",
            "Rust": "rs",
            "C#": "cs",
            "Swift": "swift",
            "Kotlin": "kt",
            "Haskell": "hs",
            "Clojure": "clj",
            "TypeScript": "ts",
            "C": "c",
            "Ruby": "rb",
            "PHP": "php",
            "Scala": "scala",
            "Perl": "pl",
            "Lua": "lua",
            "OCaml": "ml",
            "F#": "fs",
        }

        # Language normalization (Rosetta Code names -> standard names)
        self.language_mapping = {
            "C++": ["C++", "Cpp", "CPP"],
            "C#": ["C#", "C sharp", "CSharp"],
            "F#": ["F#", "F sharp", "FSharp"],
            "JavaScript": ["JavaScript", "Javascript", "JS"],
            "TypeScript": ["TypeScript", "Typescript"],
            "Python": ["Python", "Python2", "Python3"],
            "Objective-C": ["Objective-C", "Objective C", "ObjC"],
        }

        # Create reverse mapping
        self.rosetta_to_standard = {}
        for standard, variants in self.language_mapping.items():
            for variant in variants:
                self.rosetta_to_standard[variant] = standard

        # Cache for API responses
        self.cache_dir = Path("cache/rosetta_code")
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def normalize_language(self, lang: str) -> str:
        """Normalize language name to standard form."""
        return self.rosetta_to_standard.get(lang, lang)

    def make_api_request(self, params: Dict) -> Dict:
        """Make rate-limited API request to MediaWiki."""
        # Add default parameters
        default_params = {"action": "query", "format": "json", "formatversion": 2}
        params.update(default_params)

        # Check cache first
        cache_key = str(hash(json.dumps(params, sort_keys=True)))
        cache_file = self.cache_dir / f"{cache_key}.json"

        if cache_file.exists():
            with open(cache_file, "r", encoding="utf-8") as f:
                return json.load(f)

        # Make request with rate limiting
        time.sleep(self.rate_limit_delay)

        try:
            response = self.session.get(self.api_url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()

            # Cache the response
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)

            return data

        except Exception as e:
            print(f"❌ API request failed: {e}")
            return {}

    def get_all_task_pages(self) -> List[str]:
        """Get list of all programming task pages."""
        print("📋 Fetching list of all programming tasks...")

        tasks = []

        # Get pages in the "Programming Tasks" category
        params = {
            "list": "categorymembers",
            "cmtitle": "Category:Programming Tasks",
            "cmlimit": "max",
            "cmtype": "page",
        }

        while True:
            data = self.make_api_request(params)

            if "query" not in data or "categorymembers" not in data["query"]:
                break

            page_titles = [page["title"] for page in data["query"]["categorymembers"]]
            tasks.extend(page_titles)

            # Check for continuation
            if "continue" not in data:
                break
            params.update(data["continue"])

        print(f"✅ Found {len(tasks)} programming tasks")
        return tasks

    def get_page_content(self, page_title: str) -> Optional[str]:
        """Get the wiki content of a page."""
        params = {"titles": page_title, "prop": "wikitext", "rvprop": "content"}

        data = self.make_api_request(params)

        if "query" not in data or "pages" not in data["query"]:
            return None

        pages = data["query"]["pages"]
        if not pages:
            return None

        page = pages[0]
        if "revisions" not in page or not page["revisions"]:
            return None

        return page["revisions"][0]["content"]

    def extract_language_sections(self, wiki_content: str) -> Dict[str, str]:
        """Extract code sections for each language from wiki content."""
        if not wiki_content:
            return {}

        sections = {}
        current_language = None
        current_content = []

        lines = wiki_content.split("\n")

        for line in lines:
            # Look for language headers (== Language Name ==)
            if line.startswith("==") and line.endswith("=="):
                # Save previous section
                if current_language and current_content:
                    sections[current_language] = "\n".join(current_content).strip()

                # Start new section
                current_language = line.strip("= ").strip()
                current_content = []

            elif current_language:
                current_content.append(line)

        # Save last section
        if current_language and current_content:
            sections[current_language] = "\n".join(current_content).strip()

        return sections

    def extract_code_from_section(self, section_content: str) -> List[str]:
        """Extract code blocks from a language section."""
        code_blocks = []

        # Pattern for code blocks: <lang language>...</lang>
        code_pattern = r"<(?:lang|syntaxhighlight)[^>]*>(.*?)</(?:lang|syntaxhighlight)>"
        matches = re.findall(code_pattern, section_content, re.DOTALL | re.IGNORECASE)

        for match in matches:
            # Clean up the code
            code = match.strip()
            if len(code) > 50:  # Skip very short snippets
                code_blocks.append(code)

        # Also look for simple code blocks (indented or within pre tags)
        if not code_blocks:
            # Try to find indented code blocks
            lines = section_content.split("\n")
            code_block = []
            in_code = False

            for line in lines:
                if line.startswith(" ") or line.startswith("\t"):
                    code_block.append(line.strip())
                    in_code = True
                elif in_code and line.strip() == "":
                    code_block.append("")
                elif in_code:
                    if code_block:
                        code = "\n".join(code_block).strip()
                        if len(code) > 50:
                            code_blocks.append(code)
                    code_block = []
                    in_code = False

            # Add final block
            if code_block:
                code = "\n".join(code_block).strip()
                if len(code) > 50:
                    code_blocks.append(code)

        return code_blocks

    def analyze_task(self, task_title: str) -> Dict:
        """Analyze a single task and extract solutions."""
        print(f"🔍 Analyzing task: {task_title}")

        # Get page content
        wiki_content = self.get_page_content(task_title)
        if not wiki_content:
            return {}

        # Extract language sections
        language_sections = self.extract_language_sections(wiki_content)

        # Extract problem description (usually at the top before first language section)
        description_lines = []
        for line in wiki_content.split("\n"):
            if line.startswith("==") and not line.startswith("==="):
                break
            description_lines.append(line)

        description = "\n".join(description_lines).strip()

        # Clean up description (remove wiki markup)
        description = re.sub(r"\{\{[^}]*\}\}", "", description)  # Remove templates
        description = re.sub(r"\[\[[^|\]]*\|([^\]]*)\]\]", r"\1", description)  # Wiki links
        description = re.sub(r"\[\[([^\]]*)\]\]", r"\1", description)  # Simple wiki links
        description = re.sub(r"'''([^']*)'''", r"\1", description)  # Bold
        description = re.sub(r"''([^']*)''", r"\1", description)  # Italic

        # Extract solutions for each language
        solutions = {}
        for lang_name, section_content in language_sections.items():
            # Normalize language name
            normalized_lang = self.normalize_language(lang_name)

            # Skip if not a priority language
            if normalized_lang not in self.priority_languages:
                continue

            # Extract code blocks
            code_blocks = self.extract_code_from_section(section_content)

            if code_blocks:
                solutions[normalized_lang] = {
                    "code_blocks": code_blocks,
                    "section_content": section_content[:500] + "..."
                    if len(section_content) > 500
                    else section_content,
                }

        return {
            "title": task_title,
            "description": description[:1000] + "..." if len(description) > 1000 else description,
            "solutions": solutions,
            "language_count": len(solutions),
            "available_languages": list(solutions.keys()),
        }

    def create_translation_pairs(self, task_data: Dict) -> List[Dict]:
        """Create cross-language translation pairs from task solutions."""
        pairs = []
        solutions = task_data["solutions"]

        # Create all possible language pairs
        languages = list(solutions.keys())

        for i, source_lang in enumerate(languages):
            for target_lang in languages[i + 1 :]:  # Avoid duplicates
                source_codes = solutions[source_lang]["code_blocks"]
                target_codes = solutions[target_lang]["code_blocks"]

                # Create pairs (use first code block of each language)
                if source_codes and target_codes:
                    # Both directions
                    pairs.append(
                        {
                            "task_title": task_data["title"],
                            "task_description": task_data["description"],
                            "source_language": source_lang,
                            "target_language": target_lang,
                            "source_code": source_codes[0],
                            "target_code": target_codes[0],
                            "pair_type": "translation",
                            "license": "GNU FDL 1.3",
                            "source_url": f"https://rosettacode.org/wiki/{quote(task_data['title'])}",
                        }
                    )

                    pairs.append(
                        {
                            "task_title": task_data["title"],
                            "task_description": task_data["description"],
                            "source_language": target_lang,
                            "target_language": source_lang,
                            "source_code": target_codes[0],
                            "target_code": source_codes[0],
                            "pair_type": "translation",
                            "license": "GNU FDL 1.3",
                            "source_url": f"https://rosettacode.org/wiki/{quote(task_data['title'])}",
                        }
                    )

        return pairs

    def extract_all_tasks(self, min_languages: int = 10) -> Dict:
        """Extract all tasks with solutions in at least min_languages."""
        print(f"🚀 Starting Rosetta Code extraction (min {min_languages} languages)...")

        # Get all task pages
        task_pages = self.get_all_task_pages()

        # Analyze each task
        valid_tasks = []
        translation_pairs = []
        language_stats = defaultdict(int)

        for task_title in tqdm(task_pages, desc="Analyzing tasks"):
            try:
                task_data = self.analyze_task(task_title)

                if task_data and task_data["language_count"] >= min_languages:
                    valid_tasks.append(task_data)

                    # Update language statistics
                    for lang in task_data["available_languages"]:
                        language_stats[lang] += 1

                    # Create translation pairs
                    pairs = self.create_translation_pairs(task_data)
                    translation_pairs.extend(pairs)

                    print(
                        f"✅ {task_title}: {task_data['language_count']} languages, {len(pairs)} pairs"
                    )

            except Exception as e:
                print(f"❌ Error processing {task_title}: {e}")
                continue

        return {
            "tasks": valid_tasks,
            "translation_pairs": translation_pairs,
            "language_stats": dict(language_stats),
            "summary": {
                "total_tasks": len(valid_tasks),
                "total_pairs": len(translation_pairs),
                "languages_found": len(language_stats),
                "extraction_date": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
        }

    def get_s3_client(self):
        """Get S3 client for SeaweedFS."""
        return boto3.client(
            "s3",
            endpoint_url=os.environ.get(
                "S3_ENDPOINT_URL", "http://seaweedfs-s3.seaweedfs.svc.cluster.local:8333"
            ),
            aws_access_key_id=os.environ.get("AWS_ACCESS_KEY_ID", "admin"),
            aws_secret_access_key=os.environ.get("AWS_SECRET_ACCESS_KEY", "admin_secret"),
        )

    def upload_to_s3(self, data: Dict) -> bool:
        """Upload extracted data to S3 with proper attribution."""
        print("📤 Uploading to S3...")

        s3 = self.get_s3_client()
        bucket = "mnemosyne-data"

        try:
            # Create bucket if needed
            try:
                s3.create_bucket(Bucket=bucket)
            except Exception:
                pass

            # Create license and attribution file
            license_text = """
GNU Free Documentation License 1.3 Attribution

This dataset contains content extracted from Rosetta Code (https://rosettacode.org/).
All content is licensed under the GNU Free Documentation License 1.3.

Original Source: https://rosettacode.org/
License: GNU FDL 1.3 (https://www.gnu.org/licenses/fdl-1.3.html)
Extraction Date: {extraction_date}

The GNU Free Documentation License permits copying, distributing and/or modifying
this document under the terms of the GNU Free Documentation License, Version 1.3.

For the complete license text, see: https://www.gnu.org/licenses/fdl-1.3.html
            """.format(
                extraction_date=data["summary"]["extraction_date"]
            )

            s3.put_object(
                Bucket=bucket,
                Key="code/rosetta_code_LICENSE.txt",
                Body=license_text.encode("utf-8"),
                ContentType="text/plain",
            )

            # Upload main dataset
            s3.put_object(
                Bucket=bucket,
                Key="code/rosetta_code_dataset.json",
                Body=json.dumps(data, indent=2, ensure_ascii=False).encode("utf-8"),
                ContentType="application/json",
            )

            # Upload translation pairs separately for easy access
            s3.put_object(
                Bucket=bucket,
                Key="code/rosetta_code_translation_pairs.json",
                Body=json.dumps(data["translation_pairs"], indent=2, ensure_ascii=False).encode(
                    "utf-8"
                ),
                ContentType="application/json",
            )

            # Create language-specific files for easier training
            by_language = defaultdict(list)
            for pair in data["translation_pairs"]:
                source_lang = pair["source_language"]
                by_language[source_lang].append(pair)

            for lang, pairs in by_language.items():
                s3.put_object(
                    Bucket=bucket,
                    Key=f"code/rosetta_code_{lang.lower()}_pairs.json",
                    Body=json.dumps(pairs, indent=2, ensure_ascii=False).encode("utf-8"),
                    ContentType="application/json",
                )

            # Upload summary statistics
            s3.put_object(
                Bucket=bucket,
                Key="code/rosetta_code_summary.json",
                Body=json.dumps(data["summary"], indent=2, ensure_ascii=False).encode("utf-8"),
                ContentType="application/json",
            )

            print("✅ Successfully uploaded to S3!")
            return True

        except Exception as e:
            print(f"❌ S3 upload failed: {e}")
            return False

    def save_locally(self, data: Dict, output_dir: str = "data/rosetta_code"):
        """Save extracted data locally."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Save main dataset
        with open(output_path / "rosetta_code_dataset.json", "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        # Save translation pairs
        with open(output_path / "translation_pairs.json", "w", encoding="utf-8") as f:
            json.dump(data["translation_pairs"], f, indent=2, ensure_ascii=False)

        # Save by language
        by_language = defaultdict(list)
        for pair in data["translation_pairs"]:
            source_lang = pair["source_language"]
            by_language[source_lang].append(pair)

        for lang, pairs in by_language.items():
            with open(output_path / f"{lang.lower()}_pairs.json", "w", encoding="utf-8") as f:
                json.dump(pairs, f, indent=2, ensure_ascii=False)

        print(f"✅ Data saved locally to {output_path}")


def main():
    """Run Rosetta Code extraction."""
    print("🌹 Rosetta Code Cross-Language Dataset Extractor")
    print("=" * 60)
    print("Extracting programming problems and solutions for cross-language learning")
    print("Focus: Problems with solutions in 10+ languages")
    print("License: All content under GNU FDL 1.3")
    print()

    # Initialize extractor
    extractor = RosettaCodeExtractor(rate_limit_delay=1.0)  # Be respectful

    # Extract data
    start_time = time.time()
    data = extractor.extract_all_tasks(min_languages=10)
    extraction_time = time.time() - start_time

    # Print summary
    summary = data["summary"]
    print(f"\n📊 Extraction Summary:")
    print(f"  ⏱️  Time taken: {extraction_time:.1f} seconds")
    print(f"  📝 Tasks found: {summary['total_tasks']}")
    print(f"  🔄 Translation pairs: {summary['total_pairs']}")
    print(f"  🗣️  Languages: {summary['languages_found']}")

    print(f"\n🔤 Language Statistics:")
    for lang, count in sorted(data["language_stats"].items(), key=lambda x: x[1], reverse=True):
        print(f"  {lang}: {count} tasks")

    print(f"\n📋 Example Problems Found:")
    for i, task in enumerate(data["tasks"][:5]):
        print(f"  {i+1}. {task['title']} ({task['language_count']} languages)")
        languages = ", ".join(task["available_languages"][:5])
        if len(task["available_languages"]) > 5:
            languages += f", +{len(task['available_languages']) - 5} more"
        print(f"     Languages: {languages}")

    # Save data
    extractor.save_locally(data)

    # Upload to S3
    if extractor.upload_to_s3(data):
        print("\n✅ Rosetta Code extraction completed successfully!")
        print("📦 Data uploaded to S3 with proper GNU FDL 1.3 attribution")
    else:
        print("\n⚠️ S3 upload failed, but data saved locally")

    print(f"\n🎯 Perfect for training tasks like:")
    print(f"  • 'Translate this Python code to Go'")
    print(f"  • 'Convert this Java algorithm to Rust'")
    print(f"  • 'Show me this C++ code in Haskell'")
    print(f"  • Cross-language code understanding")


if __name__ == "__main__":
    main()
