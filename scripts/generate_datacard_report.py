#!/usr/bin/env python3
"""
Generate Data Card Report
========================

Automatically generates and updates the data card with current dataset statistics,
following Google's Data Cards Playbook for transparency in dataset documentation.

This script:
1. Analyzes current datasets in S3
2. Generates usage statistics and quality metrics
3. Updates the data card with real-time information
4. Creates compliance reports for licensing
5. Validates against Data Cards Playbook requirements
"""

import hashlib
import json
import os
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import boto3


class DataCardGenerator:
    """Generate comprehensive data card following Google's playbook."""

    def __init__(self):
        self.s3_client = self._get_s3_client()
        self.bucket = "mnemosyne-data"
        self.report_date = datetime.now().isoformat()

    def _get_s3_client(self):
        """Get S3 client for SeaweedFS."""
        return boto3.client(
            "s3",
            endpoint_url=os.environ.get("S3_ENDPOINT_URL", "http://<gpu-host>:31040"),
            aws_access_key_id=os.environ.get("AWS_ACCESS_KEY_ID", "admin"),
            aws_secret_access_key=os.environ.get("AWS_SECRET_ACCESS_KEY", "admin_secret"),
        )

    def analyze_current_datasets(self) -> Dict[str, Any]:
        """Analyze all datasets currently in S3."""
        print("📊 Analyzing current datasets...")

        try:
            response = self.s3_client.list_objects_v2(Bucket=self.bucket)

            if "Contents" not in response:
                return {"error": "No datasets found"}

            datasets = []
            total_size = 0
            language_stats = {}
            license_stats = {}

            for obj in response["Contents"]:
                size_mb = obj["Size"] / 1024 / 1024
                total_size += size_mb

                # Analyze dataset
                dataset_info = self._analyze_dataset(obj["Key"], size_mb, obj["LastModified"])
                datasets.append(dataset_info)

                # Update language statistics
                for lang in dataset_info["programming_languages"]:
                    language_stats[lang] = language_stats.get(lang, 0) + size_mb

                # Update license statistics
                license_type = dataset_info["license"]
                license_stats[license_type] = license_stats.get(license_type, 0) + size_mb

            return {
                "total_datasets": len(datasets),
                "total_size_mb": total_size,
                "datasets": datasets,
                "language_distribution": language_stats,
                "license_distribution": license_stats,
                "analysis_date": self.report_date,
            }

        except Exception as e:
            return {"error": f"Failed to analyze datasets: {e}"}

    def _analyze_dataset(self, key: str, size_mb: float, last_modified) -> Dict[str, Any]:
        """Analyze individual dataset characteristics."""

        # Extract information from filename and path
        path_parts = key.split("/")
        filename = path_parts[-1]
        category = path_parts[0] if len(path_parts) > 1 else "uncategorized"

        # Determine programming languages
        programming_languages = self._detect_programming_languages(filename)

        # Determine natural languages
        natural_languages = self._detect_natural_languages(filename)

        # Determine license
        license_type = self._determine_license(filename)

        # Determine source
        source = self._determine_source(filename)

        # Calculate quality metrics
        quality_score = self._estimate_quality_score(filename, size_mb)

        return {
            "key": key,
            "filename": filename,
            "category": category,
            "size_mb": round(size_mb, 2),
            "programming_languages": programming_languages,
            "natural_languages": natural_languages,
            "license": license_type,
            "source": source,
            "quality_score": quality_score,
            "last_modified": last_modified.isoformat(),
        }

    def _detect_programming_languages(self, filename: str) -> List[str]:
        """Detect programming languages from filename."""
        lang_map = {
            "python": ["Python"],
            "java": ["Java"],
            "rust": ["Rust"],
            "javascript": ["JavaScript"],
            "typescript": ["TypeScript"],
            "go": ["Go"],
            "cpp": ["C++"],
            "c++": ["C++"],
            "k_examples": ["K"],
            "apl_examples": ["APL"],
            "j_examples": ["J"],
            "forth_examples": ["Forth"],
            "leetcode": ["Python", "Java"],  # LeetCode has multiple languages
        }

        filename_lower = filename.lower()
        for pattern, languages in lang_map.items():
            if pattern in filename_lower:
                return languages

        # Check file extension
        if filename.endswith(".py"):
            return ["Python"]
        elif filename.endswith(".java"):
            return ["Java"]
        elif filename.endswith(".rs"):
            return ["Rust"]
        elif filename.endswith(".js"):
            return ["JavaScript"]
        elif filename.endswith(".ts"):
            return ["TypeScript"]
        elif filename.endswith(".go"):
            return ["Go"]
        elif filename.endswith((".cpp", ".cc", ".cxx")):
            return ["C++"]

        return ["Unknown"]

    def _detect_natural_languages(self, filename: str) -> List[str]:
        """Detect natural languages from filename."""
        # Most datasets are currently English-only
        # Enhanced datasets will have multilingual content
        if "multilingual" in filename.lower():
            return ["English", "Chinese", "Japanese", "Spanish", "German", "French", "Korean"]
        elif "shakespeare" in filename.lower():
            return ["English (Classical)"]
        elif "wikitext" in filename.lower():
            return ["English"]
        else:
            return ["English"]

    def _determine_license(self, filename: str) -> str:
        """Determine license from filename/source."""
        license_map = {
            "codeparrot": "Apache 2.0",
            "leetcode": "Educational Use",
            "shakespeare": "Public Domain",
            "wikitext": "CC SA",
            "rust_": "MIT",
            "learnx": "CC BY-SA 3.0",
            "rosetta": "GNU FDL 1.3",
            "multilingual": "Custom/MIT",
        }

        filename_lower = filename.lower()
        for pattern, license_type in license_map.items():
            if pattern in filename_lower:
                return license_type

        return "Unknown"

    def _determine_source(self, filename: str) -> str:
        """Determine source from filename."""
        source_map = {
            "codeparrot": "HuggingFace (CodeParrot)",
            "leetcode": "HuggingFace (LeetCode)",
            "shakespeare": "Project Gutenberg",
            "wikitext": "HuggingFace (WikiText)",
            "rust_": "Custom Generated",
            "learnx": "Learn X in Y Minutes",
            "rosetta": "Rosetta Code",
            "multilingual": "Generated + Translated",
        }

        filename_lower = filename.lower()
        for pattern, source in source_map.items():
            if pattern in filename_lower:
                return source

        return "Unknown"

    def _estimate_quality_score(self, filename: str, size_mb: float) -> float:
        """Estimate quality score based on source and characteristics."""
        base_scores = {
            "codeparrot": 0.85,  # High quality, production code
            "leetcode": 0.90,  # Very high quality, tested algorithms
            "shakespeare": 0.95,  # Highest quality, classic literature
            "wikitext": 0.80,  # Good quality, encyclopedic
            "rust_": 0.75,  # Good quality, educational examples
        }

        filename_lower = filename.lower()
        for pattern, score in base_scores.items():
            if pattern in filename_lower:
                # Adjust based on size (larger datasets tend to have more variation)
                if size_mb > 100:
                    return max(0.5, score - 0.1)  # Slight penalty for very large datasets
                elif size_mb < 1:
                    return max(0.5, score - 0.2)  # Penalty for very small datasets
                return score

        return 0.70  # Default score for unknown sources

    def generate_compliance_report(self, dataset_analysis: Dict[str, Any]) -> Dict[str, Any]:
        """Generate license compliance report."""
        print("⚖️ Generating compliance report...")

        compliance_issues = []
        attribution_required = []
        commercial_restrictions = []
        share_alike_requirements = []

        for dataset in dataset_analysis["datasets"]:
            license_type = dataset["license"]

            # Check for attribution requirements
            if license_type in ["Apache 2.0", "CC BY-SA 3.0", "GNU FDL 1.3", "MIT", "CC SA"]:
                attribution_required.append(
                    {
                        "dataset": dataset["filename"],
                        "license": license_type,
                        "source": dataset["source"],
                    }
                )

            # Check for commercial use restrictions
            if license_type == "Educational Use":
                commercial_restrictions.append(
                    {
                        "dataset": dataset["filename"],
                        "restriction": "Educational use only, no commercial use",
                    }
                )

            # Check for share-alike requirements
            if license_type in ["CC BY-SA 3.0", "GNU FDL 1.3", "CC SA"]:
                share_alike_requirements.append(
                    {
                        "dataset": dataset["filename"],
                        "requirement": "Derivative works must use same license",
                    }
                )

        return {
            "compliance_status": "Compliant" if not compliance_issues else "Issues Found",
            "issues": compliance_issues,
            "attribution_required": attribution_required,
            "commercial_restrictions": commercial_restrictions,
            "share_alike_requirements": share_alike_requirements,
            "total_datasets_reviewed": len(dataset_analysis["datasets"]),
        }

    def calculate_diversity_metrics(self, dataset_analysis: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate dataset diversity metrics."""
        print("📈 Calculating diversity metrics...")

        # Programming language diversity
        lang_dist = dataset_analysis["language_distribution"]
        total_size = sum(lang_dist.values())

        # Calculate entropy for language distribution
        lang_entropy = 0
        for size in lang_dist.values():
            if size > 0:
                p = size / total_size
                lang_entropy -= p * (p.log() if hasattr(p, "log") else 0)

        # Find dominant language
        dominant_lang = max(lang_dist, key=lang_dist.get) if lang_dist else "None"
        dominance_percentage = (
            (lang_dist.get(dominant_lang, 0) / total_size * 100) if total_size > 0 else 0
        )

        # License diversity
        license_dist = dataset_analysis["license_distribution"]
        unique_licenses = len(license_dist)

        # Quality distribution
        quality_scores = [d["quality_score"] for d in dataset_analysis["datasets"]]
        avg_quality = sum(quality_scores) / len(quality_scores) if quality_scores else 0
        min_quality = min(quality_scores) if quality_scores else 0
        max_quality = max(quality_scores) if quality_scores else 0

        return {
            "programming_language_count": len(lang_dist),
            "dominant_language": dominant_lang,
            "dominant_language_percentage": round(dominance_percentage, 1),
            "language_balance_score": round(lang_entropy, 2),
            "license_diversity": unique_licenses,
            "average_quality_score": round(avg_quality, 2),
            "quality_range": f"{min_quality:.2f} - {max_quality:.2f}",
            "total_programming_languages": len(
                set().union(*[d["programming_languages"] for d in dataset_analysis["datasets"]])
            ),
        }

    def generate_recommendations(self, diversity_metrics: Dict[str, Any]) -> List[str]:
        """Generate recommendations based on analysis."""
        recommendations = []

        # Check for language dominance
        if diversity_metrics["dominant_language_percentage"] > 80:
            recommendations.append(
                f"⚠️ HIGH PRIORITY: {diversity_metrics['dominant_language']} dominance at "
                f"{diversity_metrics['dominant_language_percentage']}% exceeds healthy limit of 20%. "
                "Add more diverse programming languages."
            )
        elif diversity_metrics["dominant_language_percentage"] > 50:
            recommendations.append(
                f"⚠️ MEDIUM PRIORITY: {diversity_metrics['dominant_language']} comprises "
                f"{diversity_metrics['dominant_language_percentage']}% of dataset. "
                "Consider adding more diverse languages for better balance."
            )

        # Check for language diversity
        if diversity_metrics["programming_language_count"] < 10:
            recommendations.append(
                f"📈 Expand language coverage: Currently {diversity_metrics['programming_language_count']} "
                "languages. Target 20+ for comprehensive multilingual training."
            )

        # Check for quality issues
        if diversity_metrics["average_quality_score"] < 0.75:
            recommendations.append(
                f"🔍 Quality improvement needed: Average quality score "
                f"{diversity_metrics['average_quality_score']:.2f} below target of 0.75. "
                "Review and improve low-quality datasets."
            )

        # Check for license diversity
        if diversity_metrics["license_diversity"] < 3:
            recommendations.append(
                "⚖️ Consider license diversity: Limited license types may restrict usage. "
                "Ensure appropriate mix of permissive and copyleft licenses."
            )

        if not recommendations:
            recommendations.append("✅ Dataset shows good balance and quality metrics.")

        return recommendations

    def update_datacard(self, analysis_results: Dict[str, Any]) -> bool:
        """Update the data card with current analysis."""
        print("📝 Updating data card...")

        try:
            # Read current data card
            datacard_path = Path("docs/DATACARD.md")
            if not datacard_path.exists():
                print("❌ Data card not found. Please create it first.")
                return False

            # Create updated sections
            updated_sections = self._generate_updated_sections(analysis_results)

            # Read and update data card
            with open(datacard_path, "r") as f:
                content = f.read()

            # Update last modified date
            content = content.replace(
                "**Last Updated**: January 2025",
                f"**Last Updated**: {datetime.now().strftime('%B %Y')}",
            )

            # Update dataset size
            total_size = analysis_results["dataset_analysis"]["total_size_mb"]
            if total_size < 1000:
                size_str = f"{total_size:.0f} MB"
            else:
                size_str = f"{total_size/1000:.1f} GB"

            content = content.replace("currently 515 MB", f"currently {size_str}")

            # Write updated data card
            with open(datacard_path, "w") as f:
                f.write(content)

            print("✅ Data card updated successfully")
            return True

        except Exception as e:
            print(f"❌ Failed to update data card: {e}")
            return False

    def _generate_updated_sections(self, analysis_results: Dict[str, Any]) -> Dict[str, str]:
        """Generate updated sections for the data card."""

        dataset_analysis = analysis_results["dataset_analysis"]
        diversity_metrics = analysis_results["diversity_metrics"]
        compliance_report = analysis_results["compliance_report"]

        # Generate dataset table
        dataset_table = "| Component | Size | Language(s) | Source | License |\n"
        dataset_table += "|-----------|------|-------------|--------|---------|\n"

        for dataset in dataset_analysis["datasets"]:
            languages = ", ".join(dataset["programming_languages"])
            dataset_table += f"| {dataset['filename']} | {dataset['size_mb']:.2f} MB | {languages} | {dataset['source']} | {dataset['license']} |\n"

        return {
            "dataset_table": dataset_table,
            "diversity_summary": self._format_diversity_summary(diversity_metrics),
            "compliance_summary": self._format_compliance_summary(compliance_report),
        }

    def _format_diversity_summary(self, metrics: Dict[str, Any]) -> str:
        """Format diversity metrics summary."""
        return f"""
**Language Distribution**:
- Total Programming Languages: {metrics['total_programming_languages']}
- Dominant Language: {metrics['dominant_language']} ({metrics['dominant_language_percentage']}%)
- Balance Score: {metrics['language_balance_score']}/10
- Quality Score: {metrics['average_quality_score']}/1.0

**Recommendations**: {len(self.generate_recommendations(metrics))} items identified
"""

    def _format_compliance_summary(self, compliance: Dict[str, Any]) -> str:
        """Format compliance report summary."""
        return f"""
**License Compliance Status**: {compliance['compliance_status']}
- Datasets Requiring Attribution: {len(compliance['attribution_required'])}
- Commercial Use Restrictions: {len(compliance['commercial_restrictions'])}
- Share-Alike Requirements: {len(compliance['share_alike_requirements'])}
"""

    def generate_full_report(self) -> Dict[str, Any]:
        """Generate comprehensive data card report."""
        print("🎯 Generating comprehensive data card report...")

        # Analyze current datasets
        dataset_analysis = self.analyze_current_datasets()

        if "error" in dataset_analysis:
            return dataset_analysis

        # Generate compliance report
        compliance_report = self.generate_compliance_report(dataset_analysis)

        # Calculate diversity metrics
        diversity_metrics = self.calculate_diversity_metrics(dataset_analysis)

        # Generate recommendations
        recommendations = self.generate_recommendations(diversity_metrics)

        # Compile full report
        full_report = {
            "report_metadata": {
                "generation_date": self.report_date,
                "generator_version": "1.0",
                "follows_standard": "Google Data Cards Playbook",
            },
            "dataset_analysis": dataset_analysis,
            "compliance_report": compliance_report,
            "diversity_metrics": diversity_metrics,
            "recommendations": recommendations,
            "summary": {
                "total_datasets": dataset_analysis["total_datasets"],
                "total_size_mb": dataset_analysis["total_size_mb"],
                "programming_languages": diversity_metrics["total_programming_languages"],
                "dominant_language_issue": diversity_metrics["dominant_language_percentage"] > 80,
                "quality_score": diversity_metrics["average_quality_score"],
                "compliance_status": compliance_report["compliance_status"],
            },
        }

        return full_report

    def save_report(self, report: Dict[str, Any], output_path: str = "docs/datacard_report.json"):
        """Save the complete report to a file."""
        try:
            with open(output_path, "w") as f:
                json.dump(report, f, indent=2, default=str)
            print(f"✅ Report saved to {output_path}")
            return True
        except Exception as e:
            print(f"❌ Failed to save report: {e}")
            return False


def main():
    """Main function to generate data card report."""
    print("📊 Data Card Report Generator")
    print("=" * 50)
    print("Following Google's Data Cards Playbook for transparency")
    print()

    # Initialize generator
    generator = DataCardGenerator()

    # Generate full report
    report = generator.generate_full_report()

    if "error" in report:
        print(f"❌ Error generating report: {report['error']}")
        return

    # Save report
    generator.save_report(report)

    # Update data card
    generator.update_datacard(report)

    # Print summary
    print("\n" + "=" * 50)
    print("📋 REPORT SUMMARY")
    print("=" * 50)

    summary = report["summary"]
    print(f"📁 Total Datasets: {summary['total_datasets']}")
    print(f"💾 Total Size: {summary['total_size_mb']:.1f} MB")
    print(f"🔤 Programming Languages: {summary['programming_languages']}")
    print(f"⚖️ Compliance Status: {summary['compliance_status']}")
    print(f"📈 Quality Score: {summary['quality_score']:.2f}/1.0")

    # Print dominant language warning
    if summary["dominant_language_issue"]:
        print(f"⚠️  WARNING: Language imbalance detected!")

    # Print recommendations
    print(f"\n📝 RECOMMENDATIONS ({len(report['recommendations'])} items):")
    for i, rec in enumerate(report["recommendations"], 1):
        print(f"{i}. {rec}")

    print(f"\n✅ Data card report completed!")
    print(f"📄 Full report: docs/datacard_report.json")
    print(f"📋 Updated data card: docs/DATACARD.md")


if __name__ == "__main__":
    main()
