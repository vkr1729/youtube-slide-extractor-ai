import urllib.request
import os

os.makedirs("models", exist_ok=True)
url = "https://github.com/Saafke/FSRCNN_Tensorflow/raw/master/models/FSRCNN_x2.pb"
dest = "models/FSRCNN_x2.pb"
if not os.path.exists(dest):
    print("Downloading FSRCNN_x2.pb...")
    urllib.request.urlretrieve(url, dest)
    print("Download complete.")
else:
    print("Model already exists.")
