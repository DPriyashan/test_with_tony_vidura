UPDATED PROPENSITY-SCORE SCENARIO FILES

1. build_ps_scenarios.py
   Replace: misspecification/build_ps_scenarios.py
   - S07 adds only X5^2.
   - S09_3_RF and S09_3_SVM add only X5^2.
   - Adds S10, S10_RF and S10_SVM: omit X4 and add X8.

2. _ps_wrapper.py
   Replace: estimators/causal_ml/_ps_wrapper.py
   - Updates the scenario-to-term lookup and RF/SVM model-class lookup.
   - Must be replaced together with build_ps_scenarios.py.

3. estimate_propensity_scores.py
   Replace: misspecification/estimate_propensity_scores.py
   - This standalone diagnostic script fits Logistic Regression only.
   - It now runs only Logistic Regression scenarios (including S10), and
     excludes RF/SVM scenarios rather than incorrectly labelling their
     Logistic Regression fits as RF/SVM results.

VALIDATION
- All 21 scenario definitions validated.
- build_ps_scenarios.py and _ps_wrapper.py agree on all scenario terms and
  model classes.
- All three files passed Python syntax compilation.
- The standalone Logistic Regression diagnostic lists 11 logit scenarios.

IMPORTANT
Replace the files in the stated project locations. Then rerun the scenario
builder to regenerate scenario_definitions.csv/json and the design-matrix
CSV files. Existing design-matrix outputs do not automatically update.
Do not start the Monte Carlo simulation until the new scenario files are in
place and a small test run completes successfully.
