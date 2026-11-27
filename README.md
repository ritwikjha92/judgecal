# judgecal

Offline calibration for an **LLM-as-a-judge**. Give it the judge's pairwise verdicts next to human
labels and it reports whether the judge can be trusted, and where it is biased.

No API calls, no dependencies: run your judge however you like, dump the verdicts to JSON, then check them here.

```json
{"id": "q1", "human": "A", "judge": "A", "judge_swapped": "B", "len_a": 410, "len_b": 220}
```

`human` and `judge` are `"A"`, `"B"` or `"tie"`. `judge_swapped` is the verdict when the two responses were
shown in the opposite order, mapped back to the original labels. `len_a` and `len_b` are optional.

## Run

```bash
pip install -e .
judgecal examples/synthetic_judgments.json
judgecal verdicts.json --min-kappa 0.6     # exit 1 if the judge is not good enough
```

## What it reports

| Field | Meaning |
| --- | --- |
| `agreement`, `kappa` | raw agreement and Cohen's kappa, which discounts agreement by chance |
| `kappa_ci95` | bootstrap interval for kappa, so a small sample is not over-read |
| `confusion_human_by_judge` | where the judge disagrees with people, for example calling human ties as wins |
| `position_bias` | how often the verdict flips when the order is swapped, and whether it favours the first or second slot |
| `length_bias` | how much more often the judge picks the longer answer than humans do |

## Reading the result

- Kappa under about 0.4 means the judge is closer to noise than to your annotators for this task.
- A high `flip_rate` means order alone changes the verdict. Average both orders or fix the prompt.
- A positive length `gap` means the judge rewards verbosity. Add length-controlled pairs to the human set.

`examples/synthetic_judgments.json` is **synthetic** (60 simulated comparisons with a judge that has a mild
length and order bias). It shows the output format and is not a measurement of any real model.

## Development

```bash
pip install -e ".[dev]" && pytest
```

MIT licensed.
