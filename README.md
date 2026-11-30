# Klasifikasi Investasi Naive Bayes (Streamlit)

## Menjalankan lokal
1. Install Python.
2. `pip install -r requirements.txt`
3. `streamlit run app.py`

## Deploy
Unggah `app.py`, `dataset_training.csv`, `requirements.txt`, dan README ke GitHub repository. Di Streamlit Community Cloud pilih repository, branch, dan `app.py`.

Aplikasi memakai categorical Naive Bayes dengan Laplace smoothing (default alpha=1), probabilitas log untuk stabilitas numerik, dan Leave-One-Out Cross Validation (LOOCV) sebagai evaluasi sederhana.
