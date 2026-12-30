"""YOLOv5 与 Deep SORT：命令行入口。"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'support'))
from engine import cli
if __name__=='__main__':cli('07')
