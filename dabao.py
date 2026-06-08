# pack_project.py
import os
import zipfile
from datetime import datetime

def pack_all_to_zip():
    # 1. 当前目录就是项目根目录
    project_dir = os.getcwd()
    project_name = os.path.basename(project_dir)

    # 2. 生成带时间的 zip 名，避免覆盖
    time_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    zip_name = f"{project_name}_{time_str}.zip"
    zip_path = os.path.join(project_dir, zip_name)

    # 3. 打包所有文件（不删任何东西）
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for root, dirs, files in os.walk(project_dir):
            for file in files:
                file_path = os.path.join(root, file)
                # 防止把当前这个 zip 自己也打包进去
                if os.path.abspath(file_path) == os.path.abspath(zip_path):
                    continue
                # 保持目录结构
                arcname = os.path.relpath(file_path, project_dir)
                zipf.write(file_path, arcname)

    print(f"✅ 打包完成：{zip_path}")

if __name__ == "__main__":
    pack_all_to_zip()