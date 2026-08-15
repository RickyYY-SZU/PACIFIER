#!/usr/bin/env python2
# -*- coding: utf-8 -*-
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"   # 一定要在任何 TF 导入前
from FINDER import FINDER

def main():
    dqn = FINDER()
    dqn.delete_others()


if __name__=="__main__":
    main()
