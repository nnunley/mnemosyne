#!/usr/bin/env python3
"""
Exercism Dataset Loader for SEDD Training
Downloads and mirrors 10 diverse programming language tracks from Exercism
"""

import json
import logging
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

import requests

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


class ExercismLoader:
    """Handles downloading and mirroring Exercism language tracks"""

    # 10 diverse programming languages representing different paradigms
    LANGUAGES = {
        # Systems Programming
        "rust": "Systems programming, memory safety, zero-cost abstractions",
        "c": "Low-level systems, manual memory management, procedural",
        # Object-Oriented
        "java": "Enterprise OOP, static typing, JVM ecosystem",
        "csharp": "Modern OOP, .NET framework, type safety",
        # Functional Programming
        "haskell": "Pure functional, lazy evaluation, strong types",
        "clojure": "Lisp dialect, immutable data, JVM functional",
        # Dynamic/Scripting
        "python": "Dynamic typing, readable syntax, batteries included",
        "javascript": "Web-focused, prototype-based, dynamic",
        # Mathematical/Scientific
        "julia": "High-performance scientific computing",
        # Modern Systems
        "go": "Concurrent, simple, compiled, modern systems",
    }

    def __init__(self, nas_host: str = "as6604t-b9cb.local", gitea_port: int = 3000):
        self.nas_host = nas_host
        self.gitea_base_url = f"http://{nas_host}:{gitea_port}"
        self.work_dir = Path(tempfile.mkdtemp(prefix="exercism_"))
        self.exercism_base = "https://github.com/exercism"

        logger.info("🚀 Exercism Dataset Loader initialized")
        logger.info(f"📁 Work directory: {self.work_dir}")
        logger.info(f"🌐 Gitea URL: {self.gitea_base_url}")

    def check_gitea_status(self) -> bool:
        """Check if Gitea is accessible"""
        try:
            response = requests.get(f"{self.gitea_base_url}/api/healthz", timeout=10)
            return response.status_code == 200
        except requests.RequestException:
            return False

    def download_language_track(self, language: str) -> Optional[Dict]:
        """Download a single language track from Exercism"""
        logger.info(f"🔄 Downloading {language} track...")

        repo_url = f"{self.exercism_base}/{language}"
        lang_dir = self.work_dir / language

        try:
            # Clone repository
            result = subprocess.run(
                ["git", "clone", "--depth", "1", repo_url, str(lang_dir)],
                capture_output=True,
                text=True,
                timeout=300,
            )

            if result.returncode != 0:
                logger.error(f"❌ Failed to clone {language}: {result.stderr}")
                return None

            # Analyze the downloaded content
            metadata = self._analyze_track(lang_dir, language)
            logger.info(f"✅ Downloaded {language}: {metadata['exercise_count']} exercises")

            return metadata

        except subprocess.TimeoutExpired:
            logger.error(f"❌ Timeout downloading {language}")
            return None
        except Exception as e:
            logger.error(f"❌ Error downloading {language}: {e}")
            return None

    def _analyze_track(self, track_dir: Path, language: str) -> Dict:
        """Analyze a downloaded track and extract metadata"""
        metadata = {
            "language": language,
            "description": self.LANGUAGES[language],
            "exercise_count": 0,
            "concept_count": 0,
            "total_files": 0,
            "total_size_mb": 0,
        }

        if not track_dir.exists():
            return metadata

        # Count exercises
        exercises_dir = track_dir / "exercises"
        if exercises_dir.exists():
            exercises = [
                d for d in exercises_dir.iterdir() if d.is_dir() and not d.name.startswith(".")
            ]
            metadata["exercise_count"] = len(exercises)

        # Count concepts
        concepts_dir = track_dir / "concepts"
        if concepts_dir.exists():
            concepts = [
                d for d in concepts_dir.iterdir() if d.is_dir() and not d.name.startswith(".")
            ]
            metadata["concept_count"] = len(concepts)

        # Count total files and size
        try:
            for file_path in track_dir.rglob("*"):
                if file_path.is_file():
                    metadata["total_files"] += 1
                    metadata["total_size_mb"] += file_path.stat().st_size

            metadata["total_size_mb"] = round(metadata["total_size_mb"] / (1024 * 1024), 2)
        except Exception as e:
            logger.warning(f"⚠️  Could not calculate size for {language}: {e}")

        return metadata

    def download_all_tracks(self) -> Dict:
        """Download all language tracks"""
        logger.info(f"📚 Downloading {len(self.LANGUAGES)} language tracks...")

        results = {
            "dataset_name": "exercism_10_languages",
            "description": "Diverse programming language exercises from Exercism",
            "total_languages": len(self.LANGUAGES),
            "successful_downloads": 0,
            "failed_downloads": 0,
            "languages": {},
            "download_summary": {
                "total_exercises": 0,
                "total_concepts": 0,
                "total_files": 0,
                "total_size_mb": 0,
            },
        }

        # Download each language
        for language in self.LANGUAGES:
            metadata = self.download_language_track(language)

            if metadata:
                results["languages"][language] = metadata
                results["successful_downloads"] += 1

                # Add to summary
                summary = results["download_summary"]
                summary["total_exercises"] += metadata["exercise_count"]
                summary["total_concepts"] += metadata["concept_count"]
                summary["total_files"] += metadata["total_files"]
                summary["total_size_mb"] += metadata["total_size_mb"]
            else:
                results["failed_downloads"] += 1
                logger.error(f"❌ Failed to download {language}")

        # Round total size
        results["download_summary"]["total_size_mb"] = round(
            results["download_summary"]["total_size_mb"], 2
        )

        return results

    def save_metadata(self, results: Dict) -> Path:
        """Save download results as metadata"""
        metadata_file = self.work_dir / "dataset_metadata.json"

        with open(metadata_file, "w") as f:
            json.dump(results, f, indent=2)

        logger.info(f"💾 Metadata saved to {metadata_file}")
        return metadata_file

    def create_training_dataset(self) -> Path:
        """Extract code samples for training"""
        logger.info("🔧 Creating training dataset...")

        dataset_file = self.work_dir / "exercism_training_data.json"
        training_data = {"format": "sedd_training", "version": "1.0", "samples": []}

        for language in self.LANGUAGES:
            lang_dir = self.work_dir / language

            if not lang_dir.exists():
                continue

            logger.info(f"📝 Extracting {language} code samples...")

            # Extract from exercises
            exercises_dir = lang_dir / "exercises"
            if exercises_dir.exists():
                for exercise_dir in exercises_dir.iterdir():
                    if not exercise_dir.is_dir():
                        continue

                    # Find code files
                    code_files = self._find_code_files(exercise_dir, language)

                    for code_file in code_files:
                        try:
                            with open(code_file, "r", encoding="utf-8") as f:
                                content = f.read()

                                if len(content.strip()) > 50:  # Skip very small files
                                    training_data["samples"].append(
                                        {
                                            "language": language,
                                            "exercise": exercise_dir.name,
                                            "file": code_file.name,
                                            "content": content,
                                            "paradigm": self.LANGUAGES[language],
                                        }
                                    )
                        except (UnicodeDecodeError, PermissionError):
                            continue

        with open(dataset_file, "w") as f:
            json.dump(training_data, f, indent=2)

        logger.info(f"💾 Training dataset saved: {len(training_data['samples'])} samples")
        return dataset_file

    def _find_code_files(self, directory: Path, language: str) -> List[Path]:
        """Find code files for a specific language"""
        extensions = {
            "python": [".py"],
            "rust": [".rs"],
            "javascript": [".js", ".ts"],
            "java": [".java"],
            "go": [".go"],
            "c": [".c", ".h"],
            "csharp": [".cs"],
            "haskell": [".hs"],
            "clojure": [".clj", ".cljs"],
            "julia": [".jl"],
        }

        target_extensions = extensions.get(language, [])
        code_files = []

        for ext in target_extensions:
            code_files.extend(directory.rglob(f"*{ext}"))

        return code_files

    def print_summary(self, results: Dict):
        """Print a nice summary of the download results"""
        print("\n🎉 Exercism Download Complete!")
        print("=" * 50)
        print("📊 Summary:")
        print(f"  • Languages: {results['successful_downloads']}/{results['total_languages']}")
        print(f"  • Total Exercises: {results['download_summary']['total_exercises']}")
        print(f"  • Total Files: {results['download_summary']['total_files']}")
        print(f"  • Total Size: {results['download_summary']['total_size_mb']} MB")
        print()

        print("📚 Languages Downloaded:")
        for lang, metadata in results["languages"].items():
            print(
                f"  • {lang}: {metadata['exercise_count']} exercises ({metadata['total_size_mb']} MB)"
            )

        if results["failed_downloads"] > 0:
            print(f"\n⚠️  Failed Downloads: {results['failed_downloads']}")

        print(f"\n📁 Data Location: {self.work_dir}")
        print(f"🌐 Ready for Gitea upload to: {self.gitea_base_url}")

    def cleanup(self):
        """Clean up temporary files"""
        if self.work_dir.exists():
            shutil.rmtree(self.work_dir)
            logger.info(f"🧹 Cleaned up {self.work_dir}")


def main():
    """Main function"""
    loader = ExercismLoader()

    try:
        # Check Gitea status
        if loader.check_gitea_status():
            logger.info("✅ Gitea is accessible")
        else:
            logger.warning("⚠️  Gitea is not accessible (will continue anyway)")

        # Download all tracks
        results = loader.download_all_tracks()

        # Save metadata
        loader.save_metadata(results)

        # Create training dataset
        loader.create_training_dataset()

        # Print summary
        loader.print_summary(results)

        print("\n🚀 Next Steps:")
        print("1. Visit http://as6604t-b9cb.local:3000 and create admin user")
        print("2. Create 'exercism' organization in Gitea")
        print("3. Upload repositories manually or via API")
        print(f"4. Use training data from: {loader.work_dir}")

    except KeyboardInterrupt:
        logger.info("🛑 Download interrupted by user")
    except Exception as e:
        logger.error(f"💥 Unexpected error: {e}")
    finally:
        # Don't auto-cleanup so user can inspect/upload the data
        logger.info(f"📁 Data preserved at: {loader.work_dir}")
        print(f"\nTo cleanup later: rm -rf {loader.work_dir}")


if __name__ == "__main__":
    main()
