# GitHub → Kaggle dataset publishing

The GitHub repository is intended to be the canonical source. A push to `main` that changes `project/**` publishes a new version of the existing Kaggle dataset:

- Dataset: `reallifestories77/rewrite-moe-v03-source`
- Required source files: `project/VERSION` and `project/src/benchmark.py`
- Kaggle credentials are stored as GitHub Actions secrets, never committed.

## One-time setup

In GitHub, open **Settings → Secrets and variables → Actions** and add:

- `KAGGLE_USERNAME`: your Kaggle username
- `KAGGLE_KEY`: the API key from Kaggle **Account → API → Create New Token**

The GitHub Actions runner must be authorized to create new versions of the target Kaggle dataset.

## Publish from a terminal

After merging source changes into `main`, run:

```bash
gh workflow run publish-kaggle.yml --repo SVJSimplify/rewrite-moe --ref main
```

Or open **Actions → Publish Kaggle dataset → Run workflow**.

A normal push to `main` touching `project/**` also triggers publishing automatically.

## Important

The workflow deliberately fails if the source project is missing. The current repository initially contained research documentation but not the runnable `project/src/` source tree. Add the complete project under `project/` before expecting a successful Kaggle publication. Do not replace the existing Kaggle dataset; this workflow versions it in place.
