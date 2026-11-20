You are a reliability engineer responsible for warehouse machine 'MACH-2015'. Analyze this asset's supplied sensor history for the window 2024-01-01 00:00 to 2024-01-07 20:00 — hourly readings of Acceleration, Velocity, and Temperature (165 samples, already standardized using the median and median absolute deviation (MAD)).

Model the asset's normal behavior using the available telemetry, then identify which channels show anomalous behavior. Select the most likely cause and the best corrective action from the alternatives below. Choose one cause and one action; option letters are not paired across the two lists.

Channel terminology:
vibration means Acceleration and/or Velocity; temperature means Temperature only; both means vibration and Temperature; none means no anomaly.

Cause options:
A. immediate alignment deviation with no thermal response
B. planned shutdown followed by controlled restart and load application
C. abrupt belt strike on structure causing simultaneous shock impact and friction surge
D. rapid deterioration of gear or bearing due to wear
E. slow alignment drift with increasing dynamics
F. transient touch by an external body that does not linger
G. lubrication degradation with minimal dynamic variation
H. modifications in operational conditions from belt tension adjustment

Action options:
A. maintain observation of incremental imbalance formation and arrange for balancing service
B. re-evaluate the adjustment of the belt tension
C. immediately check for roller lock-up when under load
D. continue monitoring early heat accumulation and plan inspection
E. urgently evaluate for major structural looseness and take steps to secure or fix it
F. monitor for any gradual alignment shifts and prepare for an accuracy alignment review
G. assess conveyor for short-term debris collision
H. immediately stop the machine to replace the bearing that exhibits a rapid transition in wear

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
