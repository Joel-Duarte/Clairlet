# Source publication instructions

Current disposition: **not published**. No remote is configured and no push has been performed. Review the release contents and repository name before publishing.

After the owner approves publication, create the GitHub repository under the approved namespace and configure `origin`. Replace `<NAMESPACE>` with that GitHub account or organization; the placeholder is not a literal shell value.

```sh
git remote add origin https://github.com/<NAMESPACE>/Clairlet.git
git push origin main
```

This command publishes only the `main` branch. Do not use `git push --all`.
