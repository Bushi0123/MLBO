# MLBO Code and Declaration
﻿
## Environment and Path Configuration
﻿
Before running the code, configure the FDTD simulation software and the source-task data required by the workflow.
﻿
Specifically:
- **Line 948** sets `lsf_file_path`, which points to the FDTD project file (`MOC_gaojie N23.fsp`) loaded by `session.load(...)`.
- **Line 950** sets the path to the source-task knowledge file (`Nv4_experience_knowledge.pkl`).
- Install a compatible FDTD package that provides the `lumapi` module, and update the two paths above according to your local environment before execution.
﻿
## Implementation Notes
﻿
1. **Objective function formulation**  
The implementation uses LCB minimization on the negative FOM. This is mathematically equivalent to UCB maximization on the reported FOM used in the manuscript.
﻿
2. **Variable name mapping**  
Some variable names in the released implementation differ from the symbols used in the manuscript:
- `X2` corresponds to `L1` in the manuscript.
- `X_yu` corresponds to `L2` in the manuscript.
﻿
These are alternative identifiers for the same physical design parameters, inherited from the original implementation. The released datasets use the implementation variable names, while the manuscript uses `L1` and `L2`. They refer to the same physical design parameters and search bounds.
﻿
3. **Source of `Nv4_experience_knowledge.pkl`**  
`Nv4_experience_knowledge.pkl` was generated from an independent \(N=4\) optimization and was not obtained through the sequential \(N=2 \rightarrow N=3 \rightarrow N=4\) optimization process.
﻿
## Files
﻿
- `Original.py`: Main implementation script.
- `MOC_gaojie N23.fsp`: FDTD simulation configuration file.
- `Nv4_experience_knowledge.pkl`: Prior task experience data.
- `run_1.csv`, `run_2.csv`, `run_3.csv`: Example run data.
﻿
## License
﻿
This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
