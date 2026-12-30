"""AlphaPose 人体姿态识别：本机网页入口。"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'support'))
from web import start
if __name__=='__main__':start('01')
