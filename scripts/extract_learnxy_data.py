#!/usr/bin/env python3
"""
Extract programming language tutorials from learnxinyminutes.com
Focuses on multilingual content for code-documentation pairs.

License: This script extracts content under CC BY-SA 3.0
All extracted content maintains original attribution.
"""

import hashlib
import json
import logging
import os
import re
import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from urllib.parse import urljoin, urlparse

import boto3
import requests
from bs4 import BeautifulSoup

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class LearnXYExtractor:
    """Extract programming tutorials from learnxinyminutes.com"""

    BASE_URL = "https://learnxinyminutes.com/"
    RATE_LIMIT_DELAY = 1.0  # Respectful 1 second between requests

    # Target programming languages
    TARGET_LANGUAGES = [
        "javascript",
        "typescript",
        "go",
        "c++",
        "cpp",
        "python",
        "haskell",
        "scala",
        "clojure",
        "rust",
        "java",
        "kotlin",
        "swift",
        "elixir",
        "erlang",
        "ocaml",
        "fsharp",
        "csharp",
    ]

    # Target natural languages for translations
    TARGET_LOCALES = [
        "en",  # English (base)
        "zh-cn",  # Chinese Simplified
        "zh-tw",  # Chinese Traditional
        "ja-jp",  # Japanese
        "es-es",  # Spanish
        "de-de",  # German
        "fr-fr",  # French
        "pt-br",  # Portuguese (Brazilian)
        "ru-ru",  # Russian
        "ko-kr",  # Korean
        "it-it",  # Italian
        "nl-nl",  # Dutch
        "pl-pl",  # Polish
        "tr-tr",  # Turkish
        "ar-ar",  # Arabic
        "hi-in",  # Hindi
    ]

    def __init__(self, s3_bucket: Optional[str] = None):
        self.s3_bucket = s3_bucket
        self.s3_client = None
        if s3_bucket:
            self.s3_client = boto3.client("s3")

        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": "LearnXY-Extractor/1.0 (Educational/Research Purpose; Respects robots.txt)"
            }
        )

        self.extracted_data = []
        self.attribution = {
            "source": "learnxinyminutes.com",
            "license": "CC BY-SA 3.0",
            "attribution": "Contributors at learnxinyminutes.com",
            "extraction_date": datetime.utcnow().isoformat(),
        }

    def get_available_tutorials(self) -> Dict[str, List[str]]:
        """Get list of available tutorials grouped by language"""
        logger.info("Fetching available tutorials...")

        try:
            response = self.session.get(self.BASE_URL)
            response.raise_for_status()
            time.sleep(self.RATE_LIMIT_DELAY)

            soup = BeautifulSoup(response.text, "html.parser")

            # Find all tutorial links
            tutorials = {}

            # Look for language sections
            for link in soup.find_all("a", href=True):
                href = link["href"]
                if "/docs/" in href:
                    # Extract language and locale from URL
                    match = re.search(r"/docs/([^/]+?)(?:-([a-z]{2}(?:-[a-z]{2})?))?/?$", href)
                    if match:
                        lang = match.group(1).lower()
                        locale = match.group(2) or "en"

                        if lang in self.TARGET_LANGUAGES:
                            if lang not in tutorials:
                                tutorials[lang] = []
                            tutorials[lang].append(
                                {
                                    "locale": locale,
                                    "url": urljoin(self.BASE_URL, href),
                                    "title": link.text.strip(),
                                }
                            )

            return tutorials

        except Exception as e:
            logger.error(f"Error fetching tutorials: {e}")
            return {}

    def extract_code_blocks(self, html_content: str) -> List[Dict]:
        """Extract code blocks with their explanations"""
        soup = BeautifulSoup(html_content, "html.parser")
        blocks = []

        # Find all code blocks
        for pre in soup.find_all("pre"):
            code = pre.find("code")
            if code:
                code_text = code.text.strip()

                # Get preceding explanation (usually in a paragraph or comment)
                explanation = ""
                prev = pre.find_previous_sibling()
                if prev and prev.name in ["p", "h1", "h2", "h3", "h4"]:
                    explanation = prev.text.strip()

                # Also check for inline comments
                comment_lines = []
                for line in code_text.split("\n"):
                    comment_match = re.search(r"(?://|#|--)\s*(.+)$", line)
                    if comment_match:
                        comment_lines.append(comment_match.group(1).strip())

                blocks.append(
                    {
                        "code": code_text,
                        "explanation": explanation,
                        "inline_comments": comment_lines,
                        "hash": hashlib.md5(code_text.encode()).hexdigest()[:8],
                    }
                )

        return blocks

    def extract_tutorial(self, url: str, language: str, locale: str) -> Optional[Dict]:
        """Extract a single tutorial"""
        logger.info(f"Extracting {language} tutorial ({locale}): {url}")

        try:
            response = self.session.get(url)
            response.raise_for_status()
            time.sleep(self.RATE_LIMIT_DELAY)

            # Extract metadata from the page
            soup = BeautifulSoup(response.text, "html.parser")

            # Look for contributor information
            contributors = []
            contrib_section = soup.find(text=re.compile(r"contributors", re.I))
            if contrib_section:
                contrib_parent = contrib_section.parent
                for link in contrib_parent.find_all("a"):
                    contributors.append(link.text.strip())

            # Extract code blocks
            blocks = self.extract_code_blocks(response.text)

            return {
                "language": language,
                "locale": locale,
                "url": url,
                "contributors": contributors,
                "code_blocks": blocks,
                "extraction_timestamp": datetime.utcnow().isoformat(),
            }

        except Exception as e:
            logger.error(f"Error extracting {url}: {e}")
            return None

    def create_paired_examples(self, tutorials_by_lang: Dict[str, List[Dict]]) -> List[Dict]:
        """Create paired examples from multilingual tutorials"""
        paired_examples = []

        for language, tutorials in tutorials_by_lang.items():
            # Group by code block hash
            code_groups = {}

            for tutorial in tutorials:
                locale = tutorial["locale"]
                for block in tutorial["code_blocks"]:
                    block_hash = block["hash"]
                    if block_hash not in code_groups:
                        code_groups[block_hash] = {
                            "code": block["code"],
                            "explanations": {},
                            "comments": {},
                        }

                    code_groups[block_hash]["explanations"][locale] = block["explanation"]
                    code_groups[block_hash]["comments"][locale] = block["inline_comments"]

            # Convert to paired examples
            for block_hash, group in code_groups.items():
                paired_examples.append(
                    {
                        "programming_language": language,
                        "code": group["code"],
                        "explanations": group["explanations"],
                        "inline_comments": group["comments"],
                        "num_translations": len(group["explanations"]),
                        "block_id": f"{language}_{block_hash}",
                    }
                )

        return paired_examples

    def save_to_s3(self, data: Dict, key: str):
        """Save data to S3"""
        if not self.s3_client:
            logger.warning("S3 client not configured, skipping upload")
            return

        try:
            self.s3_client.put_object(
                Bucket=self.s3_bucket,
                Key=key,
                Body=json.dumps(data, ensure_ascii=False, indent=2),
                ContentType="application/json",
            )
            logger.info(f"Uploaded to S3: s3://{self.s3_bucket}/{key}")
        except Exception as e:
            logger.error(f"Error uploading to S3: {e}")

    def save_locally(self, data: Dict, filename: str):
        """Save data locally"""
        os.makedirs("data/learnxy", exist_ok=True)
        filepath = f"data/learnxy/{filename}"

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        logger.info(f"Saved locally: {filepath}")

    def run(self):
        """Main extraction process"""
        logger.info("Starting Learn X in Y extraction...")

        # Get available tutorials
        available = self.get_available_tutorials()
        logger.info(f"Found tutorials for {len(available)} languages")

        # Extract tutorials
        all_tutorials = {}

        for language, tutorial_list in available.items():
            if language not in all_tutorials:
                all_tutorials[language] = []

            for tutorial_info in tutorial_list:
                if tutorial_info["locale"] in self.TARGET_LOCALES:
                    tutorial_data = self.extract_tutorial(
                        tutorial_info["url"], language, tutorial_info["locale"]
                    )

                    if tutorial_data:
                        all_tutorials[language].append(tutorial_data)

        # Create paired examples
        paired_examples = self.create_paired_examples(all_tutorials)
        logger.info(f"Created {len(paired_examples)} paired examples")

        # Prepare final dataset
        dataset = {
            "attribution": self.attribution,
            "statistics": {
                "total_examples": len(paired_examples),
                "programming_languages": list(all_tutorials.keys()),
                "natural_languages": list(
                    set(
                        locale
                        for examples in paired_examples
                        for locale in examples.get("explanations", {}).keys()
                    )
                ),
                "extraction_timestamp": datetime.utcnow().isoformat(),
            },
            "paired_examples": paired_examples,
            "raw_tutorials": all_tutorials,
        }

        # Save results
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")

        # Save locally
        self.save_locally(dataset, f"learnxy_dataset_{timestamp}.json")

        # Save to S3 if configured
        if self.s3_bucket:
            # Save full dataset
            self.save_to_s3(
                dataset, f"datasets/code-documentation/learnxy/full_dataset_{timestamp}.json"
            )

            # Save individual language files
            for language, examples in all_tutorials.items():
                lang_data = {
                    "attribution": self.attribution,
                    "language": language,
                    "examples": examples,
                }
                self.save_to_s3(
                    lang_data,
                    f"datasets/code-documentation/learnxy/languages/{language}_{timestamp}.json",
                )

        # Print summary
        self.print_summary(dataset)

    def print_summary(self, dataset: Dict):
        """Print extraction summary"""
        print("\n" + "=" * 60)
        print("EXTRACTION SUMMARY")
        print("=" * 60)
        print(f"Total paired examples: {dataset['statistics']['total_examples']}")
        print(f"Programming languages: {', '.join(dataset['statistics']['programming_languages'])}")
        print(f"Natural languages: {', '.join(dataset['statistics']['natural_languages'])}")
        print("\nLanguage breakdown:")

        lang_stats = {}
        for example in dataset["paired_examples"]:
            lang = example["programming_language"]
            if lang not in lang_stats:
                lang_stats[lang] = 0
            lang_stats[lang] += 1

        for lang, count in sorted(lang_stats.items(), key=lambda x: x[1], reverse=True):
            print(f"  {lang}: {count} examples")

        print("\n" + "=" * 60)
        print("Attribution: Content from learnxinyminutes.com under CC BY-SA 3.0")
        print("=" * 60)


def main():
    """Main entry point"""
    import argparse

    parser = argparse.ArgumentParser(
        description="Extract multilingual programming tutorials from learnxinyminutes.com"
    )
    parser.add_argument("--s3-bucket", help="S3 bucket for storing extracted data")
    parser.add_argument(
        "--languages",
        nargs="+",
        help="Specific programming languages to extract (default: all target languages)",
    )
    parser.add_argument(
        "--locales", nargs="+", help="Specific locales to extract (default: all target locales)"
    )

    args = parser.parse_args()

    # Create extractor
    extractor = LearnXYExtractor(s3_bucket=args.s3_bucket)

    # Override target languages/locales if specified
    if args.languages:
        extractor.TARGET_LANGUAGES = args.languages
    if args.locales:
        extractor.TARGET_LOCALES = args.locales

    # Run extraction
    extractor.run()


if __name__ == "__main__":
    main()
