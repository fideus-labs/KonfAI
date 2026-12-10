# KonfAI. GitHub Copilot Instructions

Follow the canonical repository instructions in `AGENTS.md`.

- Never commit directly to `main`; always use a focused feature branch.
- Keep each diff small and open a pull request for review.
- Do not merge your own pull request.
- Use Conventional Commits.
- Add your co-author trailer to a commit you write, and end a pull request you open with a line saying it was generated, as `AGENTS.md` describes.
- Run `pixi run format`, `pixi run check`, and relevant pre-commit hooks before finalising.
- Do not introduce dependencies silently or load complete medical imaging datasets into RAM.
