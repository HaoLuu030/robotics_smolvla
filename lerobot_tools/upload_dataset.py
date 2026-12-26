"""Upload a local batch to a new private Hugging Face dataset."""

import argparse
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lerobot_tools.validate_lerobot import load_batch


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path, help="Raw batch or LeRobot export directory")
    parser.add_argument("--repo-id", required=True, help="New Hub dataset ID in owner/name format")
    parser.add_argument("--dry-run", action="store_true", help="Check the local batch without publishing")
    args = parser.parse_args(argv)
    from huggingface_hub import HfApi
    from huggingface_hub.utils import validate_repo_id

    try:
        validate_repo_id(args.repo_id)
        if "/" not in args.repo_id:
            parser.error("--repo-id must be in owner/name format")
        dataset = load_batch(args.batch, args.repo_id)
        print(f"Export: {dataset.root} ({dataset.num_episodes} episodes)")
        print(f"Private dataset: {args.repo_id}")
        if args.dry_run:
            return

        HfApi().create_repo(repo_id=args.repo_id, repo_type="dataset", private=True, exist_ok=False)
        dataset.push_to_hub(private=True, tags=["so101", "isaac-sim", "lerobot", "smolvla"])
    except (OSError, KeyError, ValueError, TypeError) as error:
        parser.error(str(error))
    print("Dataset uploaded successfully!")


if __name__ == "__main__":
    main()
