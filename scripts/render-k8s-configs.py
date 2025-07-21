#!/usr/bin/env python3
"""
Render Kubernetes configuration files from Jinja templates using .env file.
"""

import argparse
import os
import sys
from pathlib import Path

import yaml
from dotenv import load_dotenv
from jinja2 import Environment, FileSystemLoader


def load_environment(env_file=".env"):
    """Load environment variables from .env file."""
    if not Path(env_file).exists():
        print(f"❌ Error: {env_file} not found!")
        print("   Please copy .env.example to .env and update with your values.")
        sys.exit(1)

    load_dotenv(env_file)

    # Ensure required variables are set
    required_vars = ["HF_TOKEN"]
    missing_vars = [
        var
        for var in required_vars
        if not os.getenv(var) or os.getenv(var) == "your_huggingface_token_here"
    ]

    if missing_vars:
        print(f"❌ Error: Missing required environment variables: {', '.join(missing_vars)}")
        print("   Please update your .env file with actual values.")
        sys.exit(1)

    return dict(os.environ)


def render_template(template_path, output_path, context):
    """Render a Jinja template with the given context."""
    template_dir = Path(template_path).parent
    template_name = Path(template_path).name

    env = Environment(loader=FileSystemLoader(template_dir))
    template = env.get_template(template_name)

    rendered = template.render(**context)

    # Validate YAML syntax
    try:
        yaml.safe_load(rendered)
    except yaml.YAMLError as e:
        print(f"❌ Error: Invalid YAML generated from template {template_path}")
        print(f"   {e}")
        sys.exit(1)

    # Write output
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(rendered)

    print(f"✅ Rendered {template_path} -> {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Render Kubernetes configs from templates")
    parser.add_argument("--env-file", default=".env", help="Path to .env file")
    parser.add_argument("--template", help="Specific template to render")
    parser.add_argument("--output", help="Output path for specific template")
    parser.add_argument(
        "--dry-run", action="store_true", help="Print rendered content without writing"
    )
    args = parser.parse_args()

    # Load environment
    context = load_environment(args.env_file)

    # Define template mappings
    template_mappings = [
        ("k8s/templates/hf-token-secret.yaml.j2", "k8s/generated/hf-token-secret.yaml"),
        # Add more templates here as needed
    ]

    # Filter templates if specific one requested
    if args.template:
        template_mappings = [(t, o) for t, o in template_mappings if t == args.template]
        if args.output:
            template_mappings = [(args.template, args.output)]

    if not template_mappings:
        print(f"❌ Error: Template {args.template} not found")
        sys.exit(1)

    # Render templates
    for template_path, output_path in template_mappings:
        if not Path(template_path).exists():
            print(f"⚠️  Warning: Template {template_path} not found, skipping")
            continue

        if args.dry_run:
            print(f"\n📄 Would render {template_path}:")
            template_dir = Path(template_path).parent
            template_name = Path(template_path).name
            env = Environment(loader=FileSystemLoader(template_dir))
            template = env.get_template(template_name)
            rendered = template.render(**context)
            print(rendered)
        else:
            render_template(template_path, output_path, context)

    if not args.dry_run:
        print("\n📝 Next steps:")
        print("1. Review the generated files in k8s/generated/")
        print("2. Apply the secret: kubectl apply -f k8s/generated/hf-token-secret.yaml")
        print("3. Use the secure RayJob configs that reference the secret")


if __name__ == "__main__":
    main()
