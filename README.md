# maeg5735-bracket-ga
# Lightweight Design of a Stepped Cantilever Bracket Using a Genetic Algorithm

## What the code does
- Closed-form stress / deflection model of a stepped cantilever (no FEA)
- Genetic algorithm: tournament selection, uniform crossover, mutation, elitism
- Validation: GA vs exhaustive enumeration (4 segments, 14,641 designs)
- Application: 8 segments, 214,358,881 designs
- Pareto study: minimum mass vs allowable tip deflection

## Requirements
Python 3.9+ (tested on 3.12)

    pip install -r requirements.txt

## How to run

    python bracket_ga.py

Runtime: about 5 seconds. A fixed random seed (42) makes the result
deterministic, so the numbers below are reproducible.

## Expected output (key lines)

    Uniform baseline: t=20 mm, mass=7.850 kg (single plate thickness)
    [A] Validation case: 4 segments
      exhaustive (14,641 designs): 5.004 kg, t=[20. 16. 10.  5.]
      GA                          : 5.004 kg, t=[20. 16. 10.  5.]
      gap to global optimum        : 0.0000 %  (2440 evaluations)
    [B] Application case: 8 segments
      design space                : 214,358,881 designs (14,641x the validation case)
      GA design                   : t=[20. 18. 16. 12. 10.  8.  5.  4.] mm
      GA mass                     : 4.563 kg (saving 41.9 % vs uniform)
      evaluations                 : 2440 (0.0011 % of design space)
      stress utilisation          : 97.7 %
      deflection                  : 1.66 mm (83.0 % of limit)

## Output files
- fig1_convergence.png : GA convergence, validation vs application
- fig2_design.png      : optimized thickness profile vs uniform baseline
- fig3_stress.png      : strength check of the optimized design
- fig4_pareto.png      : stiffness–mass trade-off
- results.csv          : all numerical results

## Files
- bracket_ga.py : model + GA + exhaustive validation + Pareto
- plot_pil.py   : figure generation (Pillow only; no matplotlib needed)
