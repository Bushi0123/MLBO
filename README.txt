Before running the code, configure the FDTD simulation software and the source-task data required by the workflow. In particular, lines 948 and 950 of the released script specify the paths needed to load the FDTD simulation environment/solver and the previously generated source-task file, respectively. Install the required FDTD software and update these two paths according to the local environment before execution. The released configuration files and example data can be used as references for the expected file format and directory structure.

1: The implementation uses LCB minimization on the negative FOM. This is mathematically equivalent to UCB maximization on the reported FOM used in the manuscript.
2: Some variable names in the released implementation differ from the symbols used in the manuscript:
- X2 corresponds to L1 in the manuscript.
- X_yu corresponds to L2 in the manuscript.
These are alternative identifiers for the same physical design parameters, inherited from the original implementation. The released datasets use the implementation variable names, while the manuscript uses L1 and L2. They refer to the same physical design parameters and search bounds.
3: "Nv4_experience_knowledge.pkl" was generated from an independent N=4 optimization and was not obtained through the sequential N=2 → N=3 → N=4 optimization process.
