# Notebooks

Read in order. Every notebook follows the same shape:
1. **Goal & assumptions** — what we model and what we ignore.
2. **Math by hand** — every step written out, with the reason for it.
3. **Code** — small, runnable; reusable parts move to `helpers/`.
4. **Experiment & result** — numbers and plots saved to `results/`.
5. **Takeaways** — what this means for the next notebook.

Notebooks load data from `../data/` and import from `../helpers/`
(each notebook starts with `sys.path.append("..")`).
