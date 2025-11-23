import os
import random
import requests
from pycocotools.coco import COCO
from tqdm import tqdm

def download_mini_coco(save_dir="images", n_images=1000):
    os.makedirs(save_dir, exist_ok=True)

    coco = COCO("annotations/captions_train2017.json")
    img_ids = coco.getImgIds()
    selected_ids = random.sample(img_ids, n_images)

    for img_id in tqdm(selected_ids, desc="Downloading COCO images"):
        img_info = coco.loadImgs(img_id)[0]
        url = img_info["coco_url"]

        try:
            r = requests.get(url, timeout=10)
            if r.status_code == 200:
                filename = os.path.join(save_dir, img_info["file_name"])
                with open(filename, "wb") as f:
                    f.write(r.content)
            else:
                print(f"Failed: {url}")
        except Exception as e:
            print(f"Error downloading {url}: {e}")

    print("Completed downloading COCO mini set")
download_mini_coco(save_dir=r"C:\Users\csaib\OneDrive\Desktop\image to text\images", n_images=1000)

