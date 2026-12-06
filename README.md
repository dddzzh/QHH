# QHH for deadline- and reliability-constrained workflow scheduling

QHH searches task orders using Q-learning and four low-level heuristics. UASA assigns tasks to servers. MG-DVFS refines the schedule by selecting execution frequencies and checking idle intervals on candidate servers.

The LLH controller maps an infeasible population best to state 0. For a feasible population best, it uses three deadline-slack regions with boundaries of 0.02 and 0.08. Improving and stalled searches occupy states 1–3 and 4–6, respectively.

## Build and run

Use CMake 3.20 or later and a C++17 compiler. From the repository root:

~~~sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel
./build/run_qhh data/CyberShake_100.xml 123 1.5 0.93 1
~~~

The arguments are the workflow DAX file, instance seed, deadline relaxation factor, reliability ratio and time budget in seconds. On Windows use build/run_qhh.exe for MinGW or build/Release/run_qhh.exe for a Visual Studio Release build. The program prints a CSV row with energy, makespan, workflow reliability, feasibility flags and measured runtime.

The simulator uses 20 edge servers and 8 cloud servers. The deadline is the HEFT-R reference makespan multiplied by the relaxation factor. The reliability target is the specified ratio multiplied by the maximum workflow reliability for the instance.

The runner measures time with std::clock(). It starts after environment construction and includes solver initialization. The original workstation experiments started their search timers after population initialization and evaluation and checked the budget between complete iterations. Time-limited runs can complete different amounts of search.

## Run a paper scan

From the repository root, run a single fixed-setting case with:

~~~sh
python scripts/run_scan.py build/run_qhh fixed local_runs/fixed_example.csv --dataset CyberShake_100 --round 0
~~~

Use deadline or reliability in place of fixed to sweep the deadline relaxation factor from 1.1 to 2.0 or the reliability ratio from 0.85 to 0.99. Each scan uses the reference time budgets and seeds from the experiments. Round r uses seed 123 + 9973 × r for r from 0 through 19. Omit the filters to run all cases. Use a new output filename for each invocation.

## Source layout

- apps/run_qhh.cpp is the command-line entry point.
- src/ and include/qhh/ contain QHH, UASA, MG-DVFS, workflow construction and simulation.
- include/qhh/run/paper_settings.h defines the search parameters used by QHH.
- data/ contains the 20 input workflow graphs in DAX format.
- scripts/run_scan.py runs batches using the Python standard library.
- third_party/tinyxml2/ contains the XML parser and its upstream license notice.
