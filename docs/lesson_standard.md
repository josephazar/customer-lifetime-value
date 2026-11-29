# Lesson standard

Every notebook in `notebooks/` follows this standard. It exists so that a reader who has never modeled customer value before can follow every lesson, and so that every number they read is one the notebook actually computed.

## 1. Audience

Beginners and intermediate analysts. Assume the reader knows basic Python, pandas and high-school probability. Assume they have **never** seen survival analysis, BTYD models, discounting or customer lifetime value before.

- Explain every technical term in plain words the first time it appears **in each lesson**, even if an earlier lesson explained it.
- Give intuition and a tiny hand-worked example (a few customers, a few numbers, small enough to check with a calculator) **before** any formula or notation.
- After every formula, add a line that starts with **In plain words:** and reads the formula aloud.
- Keep the complexity in the problem, not in the explanation. Realistic data and messy business questions are welcome; jargon is not.

## 2. Structure of a lesson

Each lesson notebook has these parts, in this order. The headings marked *(required)* are checked by `scripts/verify_content.py`.

1. `# <part>.<lesson> <Title>`: for example `# 1.1 What customer lifetime value is`.
2. A one-paragraph summary of the lesson in plain words.
3. `## What you will learn` *(required)*: 3 to 6 bullets a newcomer can read.
4. `## Before you start`: prerequisites (earlier lessons), the time it takes, and the business story in two or three sentences.
5. The body: numbered sections (`## 1. ...`, `## 2. ...`). Each section moves from a question, to an explanation, to code, to output, to an interpretation of that output.
6. `## Common mistakes` *(required)*: the traps this topic sets, each with why it hurts and how to avoid it.
7. `## Try it yourself` *(required)*: 2 to 4 small exercises that change one thing in the notebook and ask what happens. Give a hint for each.
8. `## Key takeaways` *(required)*: at most 6 bullets.
9. `## Where this fits`: what comes next, with relative links to the next lessons.
10. `## References` *(required)*: papers, books and documentation, with authors, year and title.

## 3. Notation used across the course

| Symbol | Meaning |
|---|---|
| `t` | a future period (day, month or year; say which) |
| `S(t)` | probability the customer is still active at period `t` (survival, retention or "alive") |
| `m(t)` | expected margin (profit, not revenue) earned in period `t` while active |
| `d(t)` | discount factor, `1 / (1 + r)^t`, with `r` the discount rate per period |
| `CLV = Σ S(t) · m(t) · d(t)` | the master identity: every model in this course is a way to fill in its three legs |
| `E[CLV] = P(retained) × E[spend \| retained]` | the two-part view used by survival and machine-learning models over a fixed horizon |
| `x`, `t_x`, `T`, `m̄` | BTYD inputs: repeat purchases (frequency), time of last purchase (recency), customer age, average repeat spend |

State the timing convention whenever you sum over periods (does the first period count, and is it discounted?).

## 4. Numbers must come from outputs

- Every number quoted in a markdown cell must match an executed output exactly, after sensible rounding.
- Prefer printing key results with labels (`print(f"Holdout MAE: {mae:.2f}")`) and quoting those values in the interpretation, or write the interpretation from code with `display(Markdown(f"..."))`.
- Never leak NumPy reprs such as `np.float64(0.3)` into printed text: format numbers explicitly.
- When an interpretation depends on a comparison ("model A beats model B"), the comparison must be visible in an output.

## 5. Code

- Each notebook is self-contained: imports at the top, data generated or loaded inside the notebook, no imports from other notebooks.
- Synthetic data comes from a documented, seeded function: `rng = np.random.default_rng(seed)` **inside** the function, so any cell can be re-run on its own.
- Real data may come only from datasets bundled with an installed package (for example the CDNOW and donations datasets shipped with `lifetimes`). The case studies in `case_studies/` are the only place that reads downloaded data.
- Check fitted models before using them (for example `a + b > 1`, `a >= 0.05` and `q > 1` for BG/NBD and Gamma-Gamma) and fit `lifetimes` models with `penalizer_coef=0` unless a fit fails to converge.
- Do not blanket-suppress warnings. Silence `FutureWarning` or `UserWarning` only if they are noise, and say so in a comment.
- Plots: one message per figure, a title, axis labels with units, a legend when there is more than one series. Use `plt.style.use("seaborn-v0_8-whitegrid")`.
- Runtime: a lesson must execute end to end in under 3 minutes on a laptop. Keep MCMC small (for example 2 to 4 chains, 500 to 1,000 draws) and say how you would scale it up.

## 6. Writing style

- Plain, direct and friendly. Short sentences. American spelling. The course voice is "we".
- No marketing language; say what a method does and where it fails.
- No filler such as "It is important to note that" or "In conclusion".
- No emojis.
- Name the assumption behind every modeling choice, and say what breaks if it fails.

## 7. Fictional businesses

Lessons use fictional companies. The course cast:

| Company | Business | Customer relationship |
|---|---|---|
| Bean & Byte | online coffee retailer | non-contractual, frequent purchases |
| Fernhill Fitness | gym chain with monthly memberships | contractual, cancel any time |
| Copperleaf Insurance | annual home-insurance policies | contractual, renews once a year |
| Harbor Lane Hotels | hotel group with a loyalty program | non-contractual, one or two stays a year |
| Pixel Forge | mobile game studio | non-contractual, rich behavioral data |
| Tallow & Twine | home-goods e-commerce store | non-contractual, moderate frequency |

Use this cast rather than inventing new companies, and never name real companies as if they were customers.

## 8. Execution

Notebooks are committed fully executed. From the repository root:

```bash
.venv/bin/python scripts/run_notebooks.py --tier all
```

or, for one lesson, from its folder:

```bash
../../.venv/bin/python -m nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.kernel_name=clv-course --ExecutePreprocessor.timeout=900 <lesson>.ipynb
```

Then run the gate:

```bash
.venv/bin/python scripts/verify_content.py
```
