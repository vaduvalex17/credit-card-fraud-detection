"""Descarcă datasetul Credit Card Fraud Detection (ULB / Kaggle mlg-ulb/creditcardfraud).

Variante:
1. Kaggle CLI (necesită ~/.kaggle/kaggle.json):
   kaggle datasets download -d mlg-ulb/creditcardfraud -p data --unzip
2. Oglinda publică identică folosită în tutorialele TensorFlow (implicit, fără cont).
"""
import hashlib
import urllib.request

from common import DATA_PATH

URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
SHA256 = "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"

if __name__ == "__main__":
    if not DATA_PATH.exists():
        print(f"Descarc {URL} -> {DATA_PATH}")
        urllib.request.urlretrieve(URL, DATA_PATH)
    digest = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
    print("sha256:", digest, "OK" if digest == SHA256 else "DIFERIT de cel așteptat!")
