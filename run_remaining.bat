@echo off
call .venv\Scripts\activate
echo Started at %time%
python analysis\fm_ablation.py --cohort radio --permutations 100 --perm-repeats 2 --splits-file analysis\outputs\fm_radio\splits.csv --out analysis\outputs\fm_radio_perm100
python analysis\fm_ablation.py --cohort lung1 --pca 5 --splits-file analysis\outputs\fm_lung1\splits.csv --out analysis\outputs\fm_lung1_pca5
python analysis\fm_ablation.py --cohort lung1 --pca 20 --splits-file analysis\outputs\fm_lung1\splits.csv --out analysis\outputs\fm_lung1_pca20
python analysis\fm_ablation.py --cohort radio --pca 5 --splits-file analysis\outputs\fm_radio\splits.csv --out analysis\outputs\fm_radio_pca5
python analysis\fm_ablation.py --cohort radio --pca 20 --splits-file analysis\outputs\fm_radio\splits.csv --out analysis\outputs\fm_radio_pca20
python scripts\compute_centroids.py --cohort radio
python analysis\fm_ablation.py --cohort radio --centroids data\real\centroids_radio.csv --max-components 1 --splits-file analysis\outputs\fm_radio\splits.csv --out analysis\outputs\fm_radio_single
python analysis\fm_ablation.py --cohort lung1 --permutations 30 --perm-repeats 1 --splits-file analysis\outputs\fm_lung1\splits.csv --out analysis\outputs\fm_lung1_perm30
echo ALL DONE at %time%
pause