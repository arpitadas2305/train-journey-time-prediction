"""Runs Level 1 -> Level 5 in order. Then start the app with: streamlit run level6_app.py"""
import subprocess, sys
for script in ["level1_understand_data.py", "level2_clean_and_features.py",
               "level3_feature_analysis.py", "level4_train_evaluate.py",
               "level5_compare_models.py"]:
    print(f"\n######## {script} ########")
    subprocess.run([sys.executable, script], check=True)
print("\nAll done. Now run:  streamlit run level6_app.py")
