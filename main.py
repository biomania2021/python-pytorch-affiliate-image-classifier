# 画像認識対応

import time
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
import numpy as np
import re
import mysql.connector
from PIL import Image
import os
import requests
import glob
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torchvision import models
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
from os.path import join, basename
import albumentations as A
from albumentations.pytorch import ToTensorV2
from dotenv import load_dotenv
load_dotenv()

# ChromeDriver設定
options = Options()
options.add_argument('--headless=new')  # ヘッドレスモードを有効化する場合
driver = None
conn = None

# --- 設定ここから ---
# スクレイピング対象のベースURL
TARGET_URL_FORMAT = "https://www.amiami.jp/top/page/list/search_result.html?s_cate_tag=1&s_st_list_preorder_available=1&s_st_list_backorder_available=1&s_st_list_newitem_available=1&page_max={page_number}" 

# 画像保存ディレクトリ
IMAGE_SAVE_DIR = "scraped_images"

# HTML出力ファイル名
OUTPUT_HTML_FILE = "新製品アフィリエイトリンク.html" # 拡張子を.htmlにすると分かりやすい

# XPathセレクタ
PRODUCT_NAME_XPATH = '//p[@class="product_name"]/a'
THUMBNAIL_XPATH = '//p[@class="product_box-img"]/a/img'
TAG_XPATH = '//div[@class="product_box-label-wrap"]/div'

# 画像認識モデル関連
CLASSIFIER_MODEL_PATH = 'model.pth'
CLASSES = ['c_toys', 'others']
# --- 設定ここまで ---


# 環境設定
from dotenv import load_dotenv
import os
load_dotenv() # 呼び出しは一度だけでOK

def scrape_product_data(driver):
    """
    WebDriverのインスタンスを受取り、商品情報をスクレイピングして
    整理されたデータの辞書を返す。

    """

    try:
        # サムネイルと情報の取得
            new_items = driver.find_elements(By.XPATH, PRODUCT_NAME_XPATH)
            thumbnails = driver.find_elements(By.XPATH,THUMBNAIL_XPATH)
            tags = driver.find_elements(By.XPATH, TAG_XPATH)

            Image_urls, Item_ID, Name_list, S_list = [], [], [], []

            for thumbnail in thumbnails:
                SRC = thumbnail.get_attribute('data-src')
                Image_urls.append(SRC)
                name = thumbnail.get_attribute('alt')
                Name_list.append(name)

            for new_item in new_items:
                j = new_item.get_attribute('href')
                id = j.split(",")[0][46:-9]
                Item_ID.append(id)

            for n in tags:
                S = n.get_attribute('title')
                if S == '予約商品':
                    S_list.append("予約")
                elif S == '入荷':
                    S_list.append("入荷")
                elif S == '在庫品':
                    S_list.append("在庫品")

            # 商品名を短縮
            cleaned_name_list  = [shorten_product_name(name) for name in Name_list]
            full_name_list = [f"{status} {name}"  for (x, y) in zip(S_list, Name_list)]

            # 取得したデータを辞書にまとめて返す
            return {
                "image_urls": image_urls,
                "item_ids": item_ids,
                "full_names": full_name_list,
                "statuses": status_list # 個別のステータスも返す
            }
    except Exception as e:
            logging.error(f"スクレイピング中にエラーが発生しました。", exc_info=True)
            # エラー時は空のデータを返す
            return {
                "image_urls": [],
                "item_ids": [],
                "full_names": [],
                "statuses": []
            }


def save_images_locally(image_urls, save_dir):
    """
    取得した画像URLのリストを受け取り、指定されたディレクトリに画像を保存する。
    """
    try:
        # ディレクトリが存在しなければ作成する
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)

        # 既存のファイルを削除
        files = glob.glob(os.path.join(save_dir, '*'))
        for f in files:
            os.remove(f)
        logging.info(f"ディレクトリ '{save_dir}' の内容を消去しました。")

        # URLから画像をダウンロードして保存
        for index, url in enumerate(image_urls):
            if not url or 'http' not in url:
                logging.warning(f"無効なURLのためスキップします: {url}")
                continue # 無効なURLはスキップ

            response = requests.get(url)
            file_path = os.path.join(save_dir, f'thumbnail_{index+1}.jpg')
            with open(file_path, 'wb') as file:
                file.write(response.content)

        logging.info(f"{len(image_urls)}件の画像を '{save_dir}' に保存しました。")
    
    except Exception as e:
        logging.error(f"画像の保存中にエラーが発生しました。", exc_info=True)

    # この関数はアクションが目的なので、明示的なreturnは不要


def natural_sort_keys(s):
    """
    ファイル名を自然順序でソートするためのキーを返す
    """
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+),s')]


# この補助関数は、他の関数の外（スクリプトの上の方）に定義しておきましょう
def natural_sort_key(s):
    """ファイル名を自然順序でソートするためのキーを返す"""
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', s)]


def classify_images(image_dir, model, device):
    """
    指定されたディレクトリ内の画像を分類し、
    対象クラスに分類された画像の元のインデックス番号のリストを返す。
    """
    try:
        logging.info(f"'{image_dir}' ディレクトリ内の画像の分類を開始します。")
        model.eval()  # モデルを評価モードに設定

        # 画像の前処理を定義
        test_transform = A.Compose([
            A.Resize(256, 256),
            A.CenterCrop(224, 224),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])

        # ディレクトリから画像ファイルを取得し、ソートする
        image_files = [os.path.join(image_dir, f) for f in os.listdir(image_dir) if f.endswith(('.jpg', '.png'))]
        image_files.sort(key=natural_sort_key)

        c_toys_indices = []
        classes = ['c_toys', 'others'] # クラス定義はここだけでOK

        for image_path in image_files:
            # ファイル名から元のインデックス番号を抽出 (例: thumbnail_1.jpg -> 0)
            try:
                file_name = os.path.basename(image_path)
                original_index = int(file_name.split('_')[1].split('.')[0]) - 1
            except (IndexError, ValueError):
                logging.warning(f"ファイル名 '{file_name}' からインデックスを抽出できませんでした。スキップします。")
                continue

            # 画像を読み込み、前処理を適用
            image = Image.open(image_path).convert('RGB')
            image_np = np.array(image)
            transformed_image = test_transform(image=image_np)['image']
            image_tensor = transformed_image.unsqueeze(0).to(device)

            # 推論を実行
            with torch.no_grad():
                output = model(image_tensor)
                _, predicted = torch.max(output, 1)
                predicted_class = classes[predicted.item()]
                if predicted_class == 'c_toys':
                    c_toys_indices.append(original_index)

        logging.info(f"分類が完了しました。対象件数: {len(c_toys_indices)}件")
        
        # この関数の仕事はここまで！インデックス番号のリストを返す
        return c_toys_indices

    except Exception as e:
        logging.error("画像分類中にエラーが発生しました。", exc_info=True)
        return []  # エラー時は空のリストを返す

def update_database(conn, products_to_update):
    """
    受け取った商品リストを元にデータベース（dataテーブルとupdateテーブル）を更新する。
    """
    if not products_to_update:
        logging.info("データベースを更新する対象商品はありませんでした。")
        return

    try:
        cursor = conn.cursor()
        # updateテーブルを一度クリア
        cursor.execute("TRUNCATE TABLE `update`")
        logging.info("`update`テーブルをクリアしました。")

        for product in products_to_update:
            # 1. `data`テーブルに存在するかチェックし、なければ追加（初回のみ）
            cursor.execute("SELECT * FROM `data` WHERE `item_id` = %s", (product['item_id'],))
            if not cursor.fetchone():
                query_data = ("INSERT INTO `data` (image_url, name, item_id, status) "
                              "VALUES (%s, %s, %s, %s)")
                cursor.execute(query_data, (
                    product['image_url'],
                    product['name'],
                    product['item_id'],
                    product['status']
                ))

            # 2. `update`テーブルに今回の更新分として追加
            query_update = ("INSERT INTO `update` (image_url, name, item_id, status) "
                            "VALUES (%s, %s, %s, %s)")
            cursor.execute(query_update, (
                product['image_url'],
                product['name'],
                product['item_id'],
                product['status']
            ))

        conn.commit()
        logging.info(f"{len(products_to_update)}件のデータをデータベースに反映しました。")

    except mysql.connector.Error as e:
        logging.error("データベース更新中にエラーが発生しました。", exc_info=True)
        conn.rollback()  # エラーが発生した場合は変更を元に戻す

def generate_html_report(conn, output_file):
    """
    データベースの`update`テーブルから最新情報を取得し、HTMLレポートを生成する。
    """
    try:
        cursor = conn.cursor()
        cursor.execute('SELECT image_url, name, item_id, status FROM `update`')
        rows = cursor.fetchall()

        if not rows:
            logging.info("HTMLレポートを生成する対象データがありませんでした。")
            return

        image_html_list = []
        text_html_list = []

        for image_url, name, item_id, status in rows:
            label = "[入荷済み] " if status == "入荷" else ""
            
            image_html = f"""
            <a class="photoA" href="アフィリエイトリンクURL{item_id}" target="_blank" rel="noopener noreferrer">
                <img src="{image_url}" alt="{name.replace('_', '')}" loading="lazy" decoding="async">
            </a>
            """
            image_html_list.append(image_html)
            
            text_html = f"""
            <br><a href="アフィリエイトリンクURL{item_id}" target="_blank">{label}{name}</a>
            """
            text_html_list.append(text_html)

        # 2種類のHTMLを結合して一つの文字列にする
        html_content = (f'<br>商品区分名 M<br>{"".join(image_html_list)}<br>{"".join(text_html_list)}<br>'
                        f'<br>商品区分名 Y<br>{"".join(image_html_list)}<br>{"".join(text_html_list)}<br>')
        
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        logging.info(f"HTMLレポートを {output_file} に生成しました。")

    except Exception as e:
        logging.error("HTML生成中にエラーが発生しました。", exc_info=True)        


def main():
    """
    プログラム全体の流れを制御する司令塔。
    """
    logging.info("プログラムを開始します。")
    driver = None
    conn = None

    try:
        # --- 1. 準備フェーズ ---
        logging.info("準備フェーズを開始します。")
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logging.info(f"使用デバイス: {device}")


        #　モデルの読み込み（PyTorch）
        logging.info(f"モデル '{CLASSIFIER_MODEL_PATH}' を読み込んでいます...")
        model = models.efficientnet_b5(pretrained=False)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, len(CLASSES))
        model.load_state_dict(torch.load(CLASSIFIER_MODEL_PATH))
        model = model.to(device)
        logging.info("モデルの読み込みが完了しました。")


         # データベース接続
        logging.info("データベースに接続しています...")
        conn = mysql.connector.connect(
            user=os.getenv("DB_USER"),
            password=os.getenv("DB_PASSWORD"),
            host=os.getenv("DB_HOST"),
            database=os.getenv("DB_DATABASE"),
            charset='utf8mb4'
        )
        logging.info("データベース接続が完了しました。")


        # WebDriverの初期化とページアクセス
        logging.info("WebDriverを初期化し、対象ページにアクセスします...")
        driver = webdriver.Chrome(options=options)
        # 複数ページをスクレイピングする場合は、scrape_product_dataの中でページ遷移させます
        # driver.get(TARGET_URL_FORMAT.format(page_number=1))
        # time.sleep(10)

        # --- 2. 処理実行フェーズ ---
        logging.info("処理実行フェーズを開始します。")

        # スクレイピング実行
        scraped_data = scrape_product_data(driver)
        if not scraped_data["item_ids"]:
            logging.info("スクレイピング対象の商品がありませんでした。")
            return

        # 画像を保存
        save_images_locally(scraped_data["image_urls"], IMAGE_SAVE_DIR)

        # 画像を分類
        target_indices = classify_images(IMAGE_SAVE_DIR, model, device)

        # 分類結果を元に、DBに入れるデータをフィルタリング
        products_to_update = []
        for index in target_indices:
            products_to_update.append({
                "image_url": scraped_data["image_urls"][index],
                "name": scraped_data["full_names"][index].split(" ", 1)[1], # "予約 "などを除いた名前
                "item_id": scraped_data["item_ids"][index],
                "status": scraped_data["statuses"][index]
            })
        logging.info(f"最終的な対象商品を{len(products_to_update)}件に絞り込みました。")

        # データベースの更新
        update_database(conn, products_to_update)

        # HTMLレポートを生成
        generate_html_report(conn, OUTPUT_HTML_FILE)
        
        logging.info("全ての処理が正常に完了しました。")

    except Exception as e:
        logging.critical("main処理で致命的なエラーが発生しました。", exc_info=True)

    finally:
        # --- 3. クリーンアップフェーズ ---
        if driver:
            driver.quit()
        if conn and conn.is_connected():
            conn.close()
        logging.info("プログラムを終了します。")

if __name__ == "__main__":
    main()