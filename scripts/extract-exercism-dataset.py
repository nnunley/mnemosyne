#!/usr/bin/env python3
"""
Extract Exercism Dataset
========================

Creates a separate training dataset from Exercism.io repositories containing
problem-solution pairs across multiple programming languages.

This creates a structured dataset ideal for:
- Cross-language code translation
- Problem-solving pattern learning
- Algorithm implementation across paradigms
- Educational code generation

Dataset Structure:
- exercism-data/ bucket (separate from mnemosyne-data)
- Organized by problem/language
- Includes tests, solutions, and problem descriptions
"""

import asyncio
import base64
import hashlib
import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import aiohttp
import boto3


class ExercismExtractor:
    """Extract high-quality problem-solution pairs from Exercism repositories."""

    def __init__(self):
        self.s3_client = self._get_s3_client()
        self.exercism_bucket = "exercism-data"
        self.session = None
        self.rate_limit_delay = 1.0  # GitHub API rate limiting

        # Priority languages for comprehensive coverage
        self.priority_languages = [
            "python",
            "javascript",
            "java",
            "rust",
            "go",
            "cpp",
            "c",
            "ruby",
            "elixir",
            "erlang",
            "haskell",
            "clojure",
            "scala",
            "swift",
            "kotlin",
            "typescript",
            "php",
            "csharp",
            "fsharp",
            "ocaml",
            "prolog",
            "scheme",
            "racket",
            "common-lisp",
            "crystal",
            "nim",
            "zig",
            "dart",
            "julia",
            "r",
        ]

        # Track extraction statistics
        self.stats = {
            "languages_processed": 0,
            "exercises_extracted": 0,
            "total_size_mb": 0,
            "problems_found": set(),
            "languages_found": set(),
        }

    def _get_s3_client(self):
        """Get S3 client for SeaweedFS."""
        return boto3.client(
            "s3",
            endpoint_url=os.environ.get("S3_ENDPOINT_URL", "http://<gpu-host>:31040"),
            aws_access_key_id=os.environ.get("AWS_ACCESS_KEY_ID", "admin"),
            aws_secret_access_key=os.environ.get("AWS_SECRET_ACCESS_KEY", "admin_secret"),
        )

    def _ensure_bucket_exists(self):
        """Ensure the exercism-data bucket exists."""
        try:
            self.s3_client.create_bucket(Bucket=self.exercism_bucket)
            print(f"✅ Created bucket: {self.exercism_bucket}")
        except Exception as e:
            if "BucketAlreadyOwnedByYou" in str(e):
                print(f"✅ Bucket {self.exercism_bucket} already exists")
            else:
                print(f"❌ Failed to create bucket: {e}")
                raise

    async def _github_api_request(self, url: str) -> Optional[Dict]:
        """Make GitHub API request with rate limiting."""
        headers = {"Accept": "application/vnd.github.v3+json"}

        # Add GitHub token if available
        github_token = os.environ.get("GITHUB_TOKEN")
        if github_token:
            headers["Authorization"] = f"token {github_token}"

        try:
            await asyncio.sleep(self.rate_limit_delay)
            async with self.session.get(url, headers=headers) as response:
                if response.status == 200:
                    return await response.json()
                elif response.status == 403:
                    print(f"⚠️ Rate limited, increasing delay")
                    self.rate_limit_delay *= 1.5
                    await asyncio.sleep(5)
                    return None
                else:
                    print(f"❌ GitHub API error {response.status} for {url}")
                    return None
        except Exception as e:
            print(f"❌ Request failed: {e}")
            return None

    async def _get_file_content(self, owner: str, repo: str, path: str) -> Optional[str]:
        """Get file content from GitHub repository."""
        url = f"https://api.github.com/repos/{owner}/{repo}/contents/{path}"
        response = await self._github_api_request(url)

        if response and "content" in response:
            try:
                content = base64.b64decode(response["content"]).decode("utf-8")
                return content
            except Exception as e:
                print(f"❌ Failed to decode {path}: {e}")
                return None
        return None

    async def _get_directory_listing(self, owner: str, repo: str, path: str) -> List[Dict]:
        """Get directory listing from GitHub repository."""
        url = f"https://api.github.com/repos/{owner}/{repo}/contents/{path}"
        response = await self._github_api_request(url)

        if response and isinstance(response, list):
            return response
        return []

    async def extract_language_track(self, language: str) -> Dict[str, Any]:
        """Extract all exercises from a specific language track."""
        print(f"🔍 Extracting {language} track...")

        track_data = {
            "language": language,
            "exercises": [],
            "metadata": {
                "extraction_date": datetime.now().isoformat(),
                "repository": f"exercism/{language}",
                "total_exercises": 0,
                "successful_extractions": 0,
            },
        }

        # Get exercises directory listing
        exercises = await self._get_directory_listing("exercism", language, "exercises")

        if not exercises:
            print(f"❌ No exercises found for {language}")
            return track_data

        # Filter to actual exercise directories
        exercise_dirs = [ex for ex in exercises if ex["type"] == "dir" and ex["name"] != ".docs"]
        track_data["metadata"]["total_exercises"] = len(exercise_dirs)

        print(f"📚 Found {len(exercise_dirs)} exercises in {language}")

        # Extract each exercise
        for exercise_info in exercise_dirs[:10]:  # Limit to first 10 for now
            exercise_name = exercise_info["name"]
            exercise_data = await self._extract_exercise(language, exercise_name)

            if exercise_data:
                track_data["exercises"].append(exercise_data)
                track_data["metadata"]["successful_extractions"] += 1

                # Track statistics
                self.stats["exercises_extracted"] += 1
                self.stats["problems_found"].add(exercise_name)
                self.stats["languages_found"].add(language)

        self.stats["languages_processed"] += 1
        return track_data

    async def _extract_exercise(
        self, language: str, exercise_name: str
    ) -> Optional[Dict[str, Any]]:
        """Extract a single exercise with all its components."""
        print(f"  📝 Extracting {exercise_name}...")

        exercise_data = {
            "name": exercise_name,
            "language": language,
            "problem_description": "",
            "solution": "",
            "test_file": "",
            "metadata": {},
            "extraction_success": False,
        }

        base_path = f"exercises/{exercise_name}"

        # Get README (problem description)
        readme_content = await self._get_file_content(
            "exercism", language, f"{base_path}/README.md"
        )
        if readme_content:
            exercise_data["problem_description"] = readme_content

        # Look for solution in .meta/solutions/
        solution_files = await self._get_directory_listing(
            "exercism", language, f"{base_path}/.meta/solutions"
        )
        if solution_files:
            # Get the first solution file
            for sol_file in solution_files:
                if sol_file["type"] == "file":
                    solution_content = await self._get_file_content(
                        "exercism", language, f"{base_path}/.meta/solutions/{sol_file['name']}"
                    )
                    if solution_content:
                        exercise_data["solution"] = solution_content
                        exercise_data["solution_filename"] = sol_file["name"]
                        break

        # Get test file (varies by language)
        test_patterns = [
            f"{exercise_name}_test.rb",  # Ruby
            f"{exercise_name}_test.py",  # Python
            f"{exercise_name}.test.js",  # JavaScript
            f"{exercise_name}_test.go",  # Go
            f"test_{exercise_name}.py",  # Python alternative
            f"{exercise_name}_tests.cpp",  # C++
            f"Tests.hs",  # Haskell
            f"{exercise_name}_test.exs",  # Elixir
        ]

        for test_pattern in test_patterns:
            test_content = await self._get_file_content(
                "exercism", language, f"{base_path}/{test_pattern}"
            )
            if test_content:
                exercise_data["test_file"] = test_content
                exercise_data["test_filename"] = test_pattern
                break

        # Check if we got the essential components
        if exercise_data["problem_description"] and exercise_data["solution"]:
            exercise_data["extraction_success"] = True
            print(f"    ✅ Successfully extracted {exercise_name}")
        else:
            print(f"    ⚠️ Incomplete extraction for {exercise_name}")

        return exercise_data if exercise_data["extraction_success"] else None

    def _upload_track_data(self, track_data: Dict[str, Any]):
        """Upload track data to S3."""
        language = track_data["language"]

        # Upload full track data as JSON
        track_json = json.dumps(track_data, indent=2, ensure_ascii=False)
        track_key = f"tracks/{language}/track_data.json"

        try:
            self.s3_client.put_object(
                Bucket=self.exercism_bucket,
                Key=track_key,
                Body=track_json.encode("utf-8"),
                ContentType="application/json",
            )

            size_mb = len(track_json.encode("utf-8")) / 1024 / 1024
            self.stats["total_size_mb"] += size_mb

            print(
                f"✅ Uploaded {language} track: {len(track_data['exercises'])} exercises ({size_mb:.2f} MB)"
            )

            # Upload individual exercises for easier access
            for exercise in track_data["exercises"]:
                self._upload_individual_exercise(language, exercise)

        except Exception as e:
            print(f"❌ Failed to upload {language} track: {e}")

    def _upload_individual_exercise(self, language: str, exercise: Dict[str, Any]):
        """Upload individual exercise files."""
        exercise_name = exercise["name"]
        base_key = f"exercises/{exercise_name}/{language}"

        try:
            # Upload problem description
            if exercise["problem_description"]:
                self.s3_client.put_object(
                    Bucket=self.exercism_bucket,
                    Key=f"{base_key}/README.md",
                    Body=exercise["problem_description"].encode("utf-8"),
                    ContentType="text/markdown",
                )

            # Upload solution
            if exercise["solution"]:
                solution_ext = Path(exercise.get("solution_filename", "solution.txt")).suffix
                self.s3_client.put_object(
                    Bucket=self.exercism_bucket,
                    Key=f"{base_key}/solution{solution_ext}",
                    Body=exercise["solution"].encode("utf-8"),
                    ContentType="text/plain",
                )

            # Upload test file
            if exercise["test_file"]:
                test_ext = Path(exercise.get("test_filename", "test.txt")).suffix
                self.s3_client.put_object(
                    Bucket=self.exercism_bucket,
                    Key=f"{base_key}/test{test_ext}",
                    Body=exercise["test_file"].encode("utf-8"),
                    ContentType="text/plain",
                )

        except Exception as e:
            print(f"❌ Failed to upload individual files for {exercise_name}: {e}")

    async def extract_complete_dataset(self, max_languages: int = 10):
        """Extract complete Exercism dataset for priority languages."""
        print("🚀 Starting Exercism dataset extraction...")
        print(f"📊 Target: {max_languages} languages with complete problem-solution pairs")

        # Ensure bucket exists
        self._ensure_bucket_exists()

        # Initialize session
        async with aiohttp.ClientSession() as session:
            self.session = session

            # Extract priority languages
            for i, language in enumerate(self.priority_languages[:max_languages]):
                print(f"\n{'='*60}")
                print(f"Processing {i+1}/{max_languages}: {language}")
                print("=" * 60)

                track_data = await self.extract_language_track(language)

                if track_data["exercises"]:
                    self._upload_track_data(track_data)
                else:
                    print(f"⚠️ No exercises extracted for {language}")

                # Brief pause between languages
                await asyncio.sleep(2)

        # Generate final report
        self._generate_extraction_report()

    def _generate_extraction_report(self):
        """Generate comprehensive extraction report."""
        report = {
            "extraction_metadata": {
                "date": datetime.now().isoformat(),
                "extractor_version": "1.0",
                "purpose": "Exercism problem-solution pairs for cross-language training",
            },
            "statistics": {
                "languages_processed": self.stats["languages_processed"],
                "total_exercises": self.stats["exercises_extracted"],
                "unique_problems": len(self.stats["problems_found"]),
                "languages_with_data": list(self.stats["languages_found"]),
                "total_size_mb": round(self.stats["total_size_mb"], 2),
            },
            "dataset_structure": {
                "bucket": self.exercism_bucket,
                "organization": {
                    "tracks/": "Complete language track data",
                    "exercises/": "Individual exercises organized by problem then language",
                    "reports/": "Extraction and analysis reports",
                },
            },
            "quality_metrics": {
                "extraction_success_rate": round(
                    self.stats["exercises_extracted"]
                    / max(1, self.stats["languages_processed"] * 10)
                    * 100,
                    1,
                ),
                "average_exercises_per_language": round(
                    self.stats["exercises_extracted"] / max(1, self.stats["languages_processed"]), 1
                ),
                "problems_covered": sorted(list(self.stats["problems_found"]))[:20],  # Sample
            },
            "usage_guidelines": {
                "training_tasks": [
                    "Cross-language code translation",
                    "Problem-solving pattern learning",
                    "Algorithm implementation training",
                    "Educational code generation",
                ],
                "data_format": "Problem description + Solution + Tests for each language",
                "license": "MIT (verify individual repositories)",
                "attribution": "Exercism.io community contributors",
            },
        }

        # Upload report
        report_json = json.dumps(report, indent=2, ensure_ascii=False)
        try:
            self.s3_client.put_object(
                Bucket=self.exercism_bucket,
                Key="reports/extraction_report.json",
                Body=report_json.encode("utf-8"),
                ContentType="application/json",
            )
            print(f"\n✅ Extraction report saved")
        except Exception as e:
            print(f"❌ Failed to save report: {e}")

        # Print summary
        print(f"\n{'='*60}")
        print("🎉 EXERCISM EXTRACTION COMPLETE")
        print("=" * 60)
        print(f"📊 Languages processed: {report['statistics']['languages_processed']}")
        print(f"📚 Total exercises: {report['statistics']['total_exercises']}")
        print(f"🧩 Unique problems: {report['statistics']['unique_problems']}")
        print(f"💾 Dataset size: {report['statistics']['total_size_mb']} MB")
        print(f"🏆 Success rate: {report['quality_metrics']['extraction_success_rate']}%")
        print(f"\n🎯 Dataset ready for cross-language training!")


async def main():
    """Main extraction function."""
    extractor = ExercismExtractor()

    # Extract comprehensive dataset
    await extractor.extract_complete_dataset(max_languages=8)


if __name__ == "__main__":
    print("🏋️ Exercism Dataset Extractor")
    print("Creating separate training set for problem-solution pairs")
    print()

    # Check for GitHub token
    if not os.environ.get("GITHUB_TOKEN"):
        print("⚠️ No GITHUB_TOKEN found. Rate limiting may be aggressive.")
        print("Set GITHUB_TOKEN environment variable for better performance.")
        print()

    asyncio.run(main())
