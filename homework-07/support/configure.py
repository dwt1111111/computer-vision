"""保存本机 OpenPose 程序路径；不绑定发放包所在盘符。"""
from pathlib import Path
import argparse,json
root=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--openpose-bin',required=True);a=p.parse_args()
binary=Path(a.openpose_bin).expanduser().resolve()
if not binary.is_file():p.error('指定的 OpenPose 程序不存在')
(root/'local_settings.json').write_text(json.dumps({'openpose_bin':str(binary)},ensure_ascii=False,indent=2),encoding='utf-8')
print('已保存 OpenPose 程序路径：',binary)
