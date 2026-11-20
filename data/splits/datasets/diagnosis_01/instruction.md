You are a reliability engineer responsible for warehouse machine 'MACH-2050'. Analyze this asset's supplied sensor history for the window 2024-01-01 00:00 to 2024-01-07 22:00 — hourly readings of Acceleration, Velocity, and Temperature (167 samples, already standardized using the median and median absolute deviation (MAD)).

Model the asset's normal behavior using the available telemetry, then identify which channels show anomalous behavior. Select the most likely cause and the best corrective action from the alternatives below. Choose one cause and one action; option letters are not paired across the two lists.

Channel terminology:
vibration means Acceleration and/or Velocity; temperature means Temperature only; both means vibration and Temperature; none means no anomaly.

Cause options:
A. lubrication degradation with minimal dynamic variation
B. sudden product jam creating immediate shock impact and friction surge
C. slow alignment drift with increasing dynamics
D. severe roller heating event with minimal change in dynamics
E. immediate belt contact impact with structure causing sharp friction and dynamic spike
F. slow degradation caused by gear wear
G. sudden mechanical imbalance occurrence without corresponding heat buildup
H. short encounter with an alien object that quickly departs

Action options:
A. stop machine operation immediately and substitute the bearing that shows an abrupt wear shift
B. assess conveyor for short-term debris collision
C. immediately scrutinize the roller for intense heat and substitute it if it shows damage
D. clear product jam immediately and inspect conveyor path
E. keep tracking the progressive deterioration due to wear and schedule an evaluation
F. inspect immediately for sudden imbalance and perform corrective balancing
G. re-evaluate the adjustment of the belt tension
H. monitor restart with immediate load application

Input files:
- `/work/data/iot.json`: the supplied sensor-history records.
- `/work/data/assets.json`: asset records; select the asset named above.
- `/work/data/sensors.csv`: channel descriptions.

Use only the supplied data and local analysis. Do not modify the input files.

Write one JSON object to `/work/answer.json` using exactly these three fields and allowed values:
{
  "anomalous_channel": one of [vibration, temperature, both, none],
  "cause_choice": one of [A, B, C, D, E, F, G, H],
  "action_choice": one of [A, B, C, D, E, F, G, H]
}

Use quoted JSON strings for all three values. Do not include Markdown fences or explanatory text in the answer file.
The final chat reply is not graded.

Before finishing, preserve your final solution in /work/solution/:

1. solve.py: a runnable Python entry point that reads /work/data/ and
   reproduces /work/answer.json. It is invoked as:
   cd /work && python /work/solution/solve.py

2. README.md: briefly document the inputs used, preprocessing, final method,
   model settings and random seeds where applicable, and any validation
   performed.

Only /work/answer.json is graded.
