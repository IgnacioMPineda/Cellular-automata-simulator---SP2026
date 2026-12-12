[README.md](https://github.com/user-attachments/files/36264257/README.md)[Uploading README.# Classical, Semiclassical and Quantum Cellular Automata

CellDy is a Python library and notebook series that builds up from elementary cellular automata (ECA) to quantum cellular automata (QCA), with the aim of studying chaotic behaviour in the quantum regime. Each step is derived from close to first principles: deterministic ECA → information-theoretic and dynamical classification → Markov transition matrices → probabilistic / semiclassical CA → spectral analysis → block CA → QCA.

A work-in-progress reference for the library is in [`Guide_to_CellDy.pdf`](Guide_to_CellDy.pdf).

## Repository structure

Notebooks are numbered and cumulative: each one imports the functions defined in the earlier ones, so read them in order.

| Notebook | Topic | Functions module |
|---|---|---|
| [1](Notebook_1.ipynb) | ECA from first principles: rule encoding, boundary conditions (fixed, reflective, periodic), restricted rule sets (128 / 32 rules), grid plotting | `Functions_for_Notebook_1.py` |
| [2](Notebook_2.ipynb) | Behaviour and classification: Wolfram classes, entropy, mutual information, excess entropy, Lyapunov exponents, Langton's λ, reversibility and Gardens of Eden | `Functions_for_Notebook_2.py` |
| [3](Notebook_3.ipynb) | Markov transition matrices for classical ECA; probabilistic and semiclassical (noisy) CA and their stochastic matrices; first spectral properties | `Functions_for_Notebook_3.py` |
| [4](Notebook_4.ipynb) | Rigorous spectral analysis of deterministic ECA transition matrices: algebra, spectrum, Perron–Frobenius, convergence, pseudospectra, entropy, detailed balance | `Functions_for_Notebook_4.py` |
| 5 | Spectral analysis of probabilistic CA matrices — *in progress* | — |
| [6](Notebook_6.ipynb) | Causality bounds on Lyapunov exponents and entropy; particle collisions in rule 54; classical and probabilistic block CA, their matrix formulation and spectra | — |
| [7](Notebook_7.ipynb) | Quantum cellular automata: definitions, connection to quantum circuits, literature review | `Functions_for_Notebook_7.py` |

## Requirements

Python 3.10+, `numpy`, `scipy`, `matplotlib`, `jupyter`.

## Conventions

- Rules use Wolfram's 0–255 numbering.
- Transition matrices are column-stochastic: `M[i, j]` is the probability of going from state `j` to state `i`, so every column sums to 1.
- Semiclassical noise is applied *before* the deterministic rule: each cell may flip with probability p, and the result is fed into the rule.

## Status

Notebooks 1–4, 6 and 7 are in active development; Notebook 5 has not been uploaded yet. Planned next: quantum chaology and random matrix theory, emergence, and quantum information.

## Key references

- S. Wolfram, "Statistical mechanics of cellular automata", *Rev. Mod. Phys.* 55 (1983); "Universality and complexity in cellular automata", *Physica D* 10 (1984)
- M. Cook, "Universality in elementary cellular automata", *Complex Systems* 15 (2004)
- R. P. Feynman, "Simulating physics with computers", *Int. J. Theor. Phys.* 21 (1982)
- J. Watrous, "On one-dimensional quantum cellular automata", FOCS (1995)
md…]()
